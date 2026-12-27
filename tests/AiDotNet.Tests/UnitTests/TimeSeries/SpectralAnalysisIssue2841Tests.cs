using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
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
            var model = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double> { NFFT = 512, UseWindowFunction = true });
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

    // A trained checkpoint with no harmonic (saved before predictions followed the harmonic fit) is refused with a
    // retraining message rather than loaded as a trained model that cannot predict.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_trained_checkpoint_without_a_harmonic_is_refused()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = TrainOnStamps(0.0, 1.0);
        typeof(SpectralAnalysisModel<double>)
            .GetField("_harmonic", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .SetValue(model, new Vector<double>(0));
        byte[] legacy = model.Serialize();

        var loaded = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>());
        var error = Assert.Throws<InvalidOperationException>(() => loaded.Deserialize(legacy));
        Assert.Contains("Retrain", error.Message);
    }

    // Eight alternating 1, -1 samples with NFFT = 4 and no taper: the periodogram analyses the first four (mean 0)
    // and normalises by their four unit weights, so the Nyquist bin is |4|^2 / 4 = 4 (it was 16 / 8 = 2).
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

    // A two-sample Hann window is [0, 0]; the two samples are analysed with a rectangular window instead, so the
    // spectrum is finite: X_k = 1 - exp(-2 pi i k / 512), P_k = 2 |X_k|^2 / 2 = 2 - 2 cos(2 pi k / 512) inside the
    // band and |X_256|^2 / 2 = 2 at Nyquist.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Two_samples_with_a_Hann_window_give_a_finite_spectrum()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Alternating(2, new SpectralAnalysisOptions<double> { NFFT = 512, UseWindowFunction = true, LagOrder = 0, SeasonalPeriod = 0 });
        var power = model.GetPeriodogram();
        Assert.Equal(257, power.Length);
        Assert.Equal(0.0, power[0], 1e-12);
        Assert.Equal(2.0 - 2.0 * Math.Cos(2 * Math.PI * 64 / 512), power[64], 1e-12);
        Assert.Equal(2.0, power[128], 1e-12);
        Assert.Equal(2.0, power[256], 1e-12);
        Assert.All(power.ToArray(), p => Assert.False(double.IsNaN(p) || double.IsInfinity(p)));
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
