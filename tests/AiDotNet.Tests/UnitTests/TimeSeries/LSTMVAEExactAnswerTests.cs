using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact-answer tests for <see cref="LSTMVAE{T}"/> (issue #2809). No reference library in the fixture venv
/// implements the LSTM-VAE (Park et al. 2018), so every quantity of a pass is checked against arithmetic done in this
/// file: the LSTM cell (gate order i, f, g, o; c' = σ(a_f)·c + σ(a_i)·tanh(a_g), h' = σ(a_o)·tanh(c')) run over the
/// window from a zero state, μ = Wμ·h + bμ and logσ² = Wσ·h + bσ from the last hidden state, the reparametrised
/// sample z = μ + exp(logσ²/2)·ε at a fixed ε, the decoder LSTM fed z at every step with x̂_t = w_o·h_t + b_o, the
/// reconstruction error Σ(x − x̂)²/n, KL = −½Σ(1 + logσ² − μ² − exp(logσ²)), the loss (error + β·KL, averaged over
/// the batch) and the anomaly score (the error of the z = μ reconstruction).
/// </summary>
/// <remarks>
/// The weights are written into the encoder/decoder tensors by field name, so the test does not depend on the flat
/// parameter order; one check copies them to a fresh model through GetParameters/SetParameters. Tolerance 1e-10: each
/// value is a few dozen O(1) products, sums, sigmoids and tanhs, so the engine and this file can differ only by
/// summation order, far below 1e-10.
/// </remarks>
public class LSTMVAEExactAnswerTests
{
    private const double Tolerance = 1e-10;

    private static LSTMVAE<double> CreateModel(int window, int latent, int hidden, double klWeight = 0.5) => new(new LSTMVAEOptions<double>
    {
        WindowSize = window,
        LatentDim = latent,
        HiddenSize = hidden,
        KLWeight = klWeight,
        Epochs = 1,
        BatchSize = 1
    });

    private static object GetField(object owner, string name)
    {
        var field = owner.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        var value = field!.GetValue(owner);
        Assert.NotNull(value);
        return value!;
    }

    private static void Fill(object owner, string name, double[] values)
    {
        var tensor = Assert.IsType<Tensor<double>>(GetField(owner, name));
        Assert.Equal(values.Length, tensor.Length);
        for (int i = 0; i < values.Length; i++) tensor[i] = values[i];
    }

    // Row-major [rows, cols] matrix with distinct, hand-chosen entries.
    private static double[] Pattern(int rows, int cols, double a, double b, double c)
    {
        var m = new double[rows * cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i * cols + j] = a * (i + 1) + b * (j + 1) + c * Math.Sin(1.0 + i + 2.0 * j) - 0.1;
        return m;
    }

    private sealed class Weights
    {
        public double[] EncWx = Array.Empty<double>(), EncWh = Array.Empty<double>(), EncB = Array.Empty<double>();
        public double[] MeanW = Array.Empty<double>(), MeanB = Array.Empty<double>();
        public double[] LogVarW = Array.Empty<double>(), LogVarB = Array.Empty<double>();
        public double[] DecWx = Array.Empty<double>(), DecWh = Array.Empty<double>(), DecB = Array.Empty<double>();
        public double[] OutW = Array.Empty<double>(), OutB = Array.Empty<double>();
    }

    private static Weights MakeWeights(int latent, int hidden) => new()
    {
        EncWx = Pattern(4 * hidden, 1, 0.07, 0.3, 0.4),
        EncWh = Pattern(4 * hidden, hidden, -0.05, 0.08, 0.3),
        EncB = Pattern(4 * hidden, 1, 0.02, -0.1, 0.2),
        MeanW = Pattern(latent, hidden, 0.3, -0.25, 0.5),
        MeanB = Pattern(latent, 1, 0.1, 0.05, 0.1),
        LogVarW = Pattern(latent, hidden, -0.2, 0.15, 0.6),
        LogVarB = Pattern(latent, 1, -0.3, 0.0, 0.2),
        DecWx = Pattern(4 * hidden, latent, 0.04, -0.06, 0.35),
        DecWh = Pattern(4 * hidden, hidden, 0.03, 0.02, -0.4),
        DecB = Pattern(4 * hidden, 1, -0.01, 0.12, 0.15),
        OutW = Pattern(1, hidden, 0.5, -0.3, 0.4),
        OutB = new[] { 0.15 },
    };

    private static void SetWeights(LSTMVAE<double> model, Weights w)
    {
        object encoder = GetField(model, "_encoder");
        object decoder = GetField(model, "_decoder");
        Fill(encoder, "_inputWeights", w.EncWx);
        Fill(encoder, "_hiddenWeights", w.EncWh);
        Fill(encoder, "_bias", w.EncB);
        Fill(encoder, "_meanWeights", w.MeanW);
        Fill(encoder, "_meanBias", w.MeanB);
        Fill(encoder, "_logVarWeights", w.LogVarW);
        Fill(encoder, "_logVarBias", w.LogVarB);
        Fill(decoder, "_inputWeights", w.DecWx);
        Fill(decoder, "_hiddenWeights", w.DecWh);
        Fill(decoder, "_bias", w.DecB);
        Fill(decoder, "_outputWeights", w.OutW);
        Fill(decoder, "_outputBias", w.OutB);
    }

    // ---------------------------------------------------------------- hand arithmetic

    private static double Sigmoid(double v) => 1.0 / (1.0 + Math.Exp(-v));

    // y = W·x + b for W [rows, x.Length] row-major.
    private static double[] Affine(double[] w, double[] b, double[] x)
    {
        var y = new double[b.Length];
        for (int i = 0; i < b.Length; i++)
        {
            double s = b[i];
            for (int j = 0; j < x.Length; j++) s += w[i * x.Length + j] * x[j];
            y[i] = s;
        }
        return y;
    }

    private static (double[] H, double[] C) LstmStep(double[] x, double[] h, double[] c, double[] wx, double[] wh, double[] b)
    {
        int hidden = h.Length;
        var fromX = Affine(wx, b, x);
        var a = Affine(wh, fromX, h);
        var hNew = new double[hidden];
        var cNew = new double[hidden];
        for (int k = 0; k < hidden; k++)
        {
            double i = Sigmoid(a[k]), f = Sigmoid(a[hidden + k]), g = Math.Tanh(a[2 * hidden + k]), o = Sigmoid(a[3 * hidden + k]);
            cNew[k] = f * c[k] + i * g;
            hNew[k] = o * Math.Tanh(cNew[k]);
        }
        return (hNew, cNew);
    }

    private sealed class HandPass
    {
        public double[] Hidden = Array.Empty<double>(), Mean = Array.Empty<double>(), LogVar = Array.Empty<double>();
        public double[] Z = Array.Empty<double>(), Reconstruction = Array.Empty<double>();
        public double Error, KL;
    }

    private static HandPass Hand(Weights w, double[] x, double[]? eps, int hidden, int window)
    {
        var h = new double[hidden];
        var c = new double[hidden];
        foreach (double value in x) (h, c) = LstmStep(new[] { value }, h, c, w.EncWx, w.EncWh, w.EncB);
        var mu = Affine(w.MeanW, w.MeanB, h);
        var lv = Affine(w.LogVarW, w.LogVarB, h);

        var z = new double[mu.Length];
        double kl = 0;
        for (int j = 0; j < mu.Length; j++)
        {
            z[j] = eps is null ? mu[j] : mu[j] + Math.Exp(lv[j] / 2) * eps[j];
            kl += 1 + lv[j] - mu[j] * mu[j] - Math.Exp(lv[j]);
        }
        kl *= -0.5;

        var hd = new double[hidden];
        var cd = new double[hidden];
        var xHat = new double[window];
        for (int t = 0; t < window; t++)
        {
            (hd, cd) = LstmStep(z, hd, cd, w.DecWx, w.DecWh, w.DecB);
            xHat[t] = Affine(w.OutW, w.OutB, hd)[0];
        }

        double error = 0;
        for (int t = 0; t < x.Length; t++) error += (x[t] - xHat[t]) * (x[t] - xHat[t]);
        return new HandPass { Hidden = h, Mean = mu, LogVar = lv, Z = z, Reconstruction = xHat, Error = error / x.Length, KL = kl };
    }

    private static Tensor<double> Rows(params double[][] rows)
    {
        var t = new Tensor<double>(new[] { rows.Length, rows[0].Length });
        for (int r = 0; r < rows.Length; r++)
            for (int j = 0; j < rows[r].Length; j++) t[r, j] = rows[r][j];
        return t;
    }

    private static void AssertRow(double[] expected, Tensor<double> actual, int row)
    {
        for (int j = 0; j < expected.Length; j++) Assert.Equal(expected[j], actual[row, j], Tolerance);
    }

    // ---------------------------------------------------------------- tests

    [Fact]
    public void OneCellStep_GivesTheHandComputedHiddenState_MeanAndLogVariance()
    {
        // WindowSize 1, one hidden unit, one latent: the encoder runs exactly one LSTM step from h0 = c0 = 0.
        var model = CreateModel(window: 1, latent: 1, hidden: 1);
        object encoder = GetField(model, "_encoder");
        Fill(encoder, "_inputWeights", new[] { 0.5, -0.3, 0.8, 0.2 });   // i, f, g, o
        Fill(encoder, "_hiddenWeights", new[] { 0.9, 0.9, 0.9, 0.9 });  // multiplies h0 = 0: no effect
        Fill(encoder, "_bias", new[] { 0.1, 1.0, -0.2, 0.05 });
        Fill(encoder, "_meanWeights", new[] { 1.5 });
        Fill(encoder, "_meanBias", new[] { -0.2 });
        Fill(encoder, "_logVarWeights", new[] { -0.8 });
        Fill(encoder, "_logVarBias", new[] { 0.1 });

        // x = 0.7: a_i = 0.5·0.7 + 0.1 = 0.45, a_f = -0.21 + 1.0 = 0.79, a_g = 0.56 - 0.2 = 0.36, a_o = 0.14 + 0.05 = 0.19.
        double cell = 1.0 / (1.0 + Math.Exp(-0.79)) * 0.0 + 1.0 / (1.0 + Math.Exp(-0.45)) * Math.Tanh(0.36);
        double hiddenState = 1.0 / (1.0 + Math.Exp(-0.19)) * Math.Tanh(cell);
        double mean = 1.5 * hiddenState - 0.2;
        double logVar = -0.8 * hiddenState + 0.1;

        var pass = model.Forward(Rows(new[] { 0.7 }), null, 1);
        Assert.Equal(hiddenState, pass.Hidden[0, 0], Tolerance);
        Assert.Equal(mean, pass.Mean[0, 0], Tolerance);
        Assert.Equal(logVar, pass.LogVar[0, 0], Tolerance);
        // Scoring decodes the mean: z = μ exactly.
        Assert.Equal(mean, pass.Latent[0, 0], Tolerance);
    }

    [Fact]
    public void Pass_AtFixedEpsilon_MatchesHandComputedEncoderSampleDecoderKLAndLoss()
    {
        const int window = 3, latent = 2, hidden = 2;
        const double beta = 0.5;
        var model = CreateModel(window, latent, hidden, beta);
        var w = MakeWeights(latent, hidden);
        SetWeights(model, w);

        double[] x1 = { 0.5, -0.25, 1.0 }, x2 = { -1.2, 0.4, 0.9 };
        double[] e1 = { 0.3, -1.1 }, e2 = { -0.7, 0.45 };
        var h1 = Hand(w, x1, e1, hidden, window);
        var h2 = Hand(w, x2, e2, hidden, window);

        var pass = model.Forward(Rows(x1, x2), Rows(e1, e2), window);

        AssertRow(h1.Hidden, pass.Hidden, 0);
        AssertRow(h2.Hidden, pass.Hidden, 1);
        AssertRow(h1.Mean, pass.Mean, 0);
        AssertRow(h2.Mean, pass.Mean, 1);
        AssertRow(h1.LogVar, pass.LogVar, 0);
        AssertRow(h2.LogVar, pass.LogVar, 1);
        AssertRow(h1.Z, pass.Latent, 0);
        AssertRow(h2.Z, pass.Latent, 1);
        AssertRow(h1.Reconstruction, pass.Reconstruction, 0);
        AssertRow(h2.Reconstruction, pass.Reconstruction, 1);
        Assert.Equal(h1.Error, pass.ReconstructionError[0], Tolerance);
        Assert.Equal(h2.Error, pass.ReconstructionError[1], Tolerance);
        Assert.Equal(h1.KL, pass.KL[0], Tolerance);
        Assert.Equal(h2.KL, pass.KL[1], Tolerance);
        // The ε actually moved z: the sample is not the mean.
        Assert.NotEqual(h1.Mean[0], h1.Z[0]);

        double expectedLoss = ((h1.Error + beta * h1.KL) + (h2.Error + beta * h2.KL)) / 2;
        Assert.Equal(expectedLoss, pass.Loss.ToArray()[0], Tolerance);
    }

    [Fact]
    public void AnomalyScore_IsTheReconstructionErrorOfTheMeanLatent()
    {
        const int window = 3, latent = 2, hidden = 2;
        var model = CreateModel(window, latent, hidden);
        var w = MakeWeights(latent, hidden);
        SetWeights(model, w);

        double[] x1 = { 0.5, -0.25, 1.0 }, x2 = { -1.2, 0.4, 0.9 };
        double expected1 = Hand(w, x1, null, hidden, window).Error;
        double expected2 = Hand(w, x2, null, hidden, window).Error;

        Assert.Equal(expected1, model.PredictSingle(new Vector<double>(x1)), Tolerance);
        Assert.Equal(expected2, model.PredictSingle(new Vector<double>(x2)), Tolerance);
        // Deterministic: scoring never samples.
        Assert.Equal(model.PredictSingle(new Vector<double>(x1)), model.PredictSingle(new Vector<double>(x1)));

        var scores = model.ComputeAnomalyScores(new Matrix<double>(new[,]
        {
            { x1[0], x1[1], x1[2] },
            { x2[0], x2[1], x2[2] }
        }));
        Assert.Equal(expected1, scores[0], Tolerance);
        Assert.Equal(expected2, scores[1], Tolerance);
    }

    [Fact]
    public void AnomalyScore_ShortWindow_IsZeroPaddedAndScoredOverItsOwnValues()
    {
        const int window = 3, latent = 2, hidden = 2;
        var model = CreateModel(window, latent, hidden);
        var w = MakeWeights(latent, hidden);
        SetWeights(model, w);

        // A two-value input is encoded as { 0.8, -0.6, 0 } and its error is the mean over the two given values.
        var full = Hand(w, new[] { 0.8, -0.6, 0.0 }, null, hidden, window);
        double expected = ((0.8 - full.Reconstruction[0]) * (0.8 - full.Reconstruction[0])
            + (-0.6 - full.Reconstruction[1]) * (-0.6 - full.Reconstruction[1])) / 2;

        Assert.Equal(expected, model.PredictSingle(new Vector<double>(new[] { 0.8, -0.6 })), Tolerance);
    }

    [Fact]
    public void SetParameters_CopiedKnownWeights_GiveTheSameHandComputedScore()
    {
        const int window = 3, latent = 2, hidden = 2;
        var source = CreateModel(window, latent, hidden);
        var w = MakeWeights(latent, hidden);
        SetWeights(source, w);

        var target = CreateModel(window, latent, hidden);
        target.SetParameters(source.GetParameters());

        var x = new[] { 0.6, -0.9, 1.4 };
        Assert.Equal(Hand(w, x, null, hidden, window).Error, target.PredictSingle(new Vector<double>(x)), Tolerance);
    }

    // The batch loss of the hand pass: (error + β·KL) averaged over the rows.
    private static double HandLoss(Weights w, double[][] rows, double[][] eps, int hidden, int window, double beta)
    {
        double sum = 0;
        for (int r = 0; r < rows.Length; r++)
        {
            var pass = Hand(w, rows[r], eps[r], hidden, window);
            sum += pass.Error + beta * pass.KL;
        }
        return sum / rows.Length;
    }

    [Fact]
    public void TapeGradients_OfARecurrentAndALogVarianceWeight_MatchCentralDifferencesOfTheHandLoss()
    {
        // Every forward quantity is pinned above, but a wrong backward (a negated decoder gradient, say) can still
        // move every tensor. Compare the tape's gradient of the batch loss with a central difference of the loss
        // computed entirely in this file, at fixed weights and fixed ε: one encoder recurrent weight (the gradient
        // runs back through z, both recurrences and the KL) and one log-variance head weight.
        const int window = 3, latent = 2, hidden = 2;
        const double beta = 0.5, h = 1e-6;
        var model = CreateModel(window, latent, hidden, beta);
        var w = MakeWeights(latent, hidden);
        SetWeights(model, w);
        double[][] rows = { new[] { 0.5, -0.25, 1.0 }, new[] { -1.2, 0.4, 0.9 } };
        double[][] eps = { new[] { 0.3, -1.1 }, new[] { -0.7, 0.45 } };

        object encoder = GetField(model, "_encoder");
        var hiddenWeights = Assert.IsType<Tensor<double>>(GetField(encoder, "_hiddenWeights"));
        var logVarWeights = Assert.IsType<Tensor<double>>(GetField(encoder, "_logVarWeights"));
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var loss = model.Forward(Rows(rows), Rows(eps), window).Loss;
            grads = tape.ComputeGradients(loss, sources: new[] { hiddenWeights, logVarWeights });
        }

        // Every entry of both weight tensors is compared, and at least one entry of each must move the loss
        // noticeably, so a zero or sign-flipped backward cannot pass on entries the loss barely depends on.
        foreach (var (tensor, values) in new (Tensor<double>, double[])[]
        {
            (hiddenWeights, w.EncWh),
            (logVarWeights, w.LogVarW),
        })
        {
            Assert.True(grads.TryGetValue(tensor, out var g), "the tape returned a gradient for the weight");
            double largest = 0.0;
            for (int index = 0; index < values.Length; index++)
            {
                double saved = values[index];
                values[index] = saved + h;
                double up = HandLoss(w, rows, eps, hidden, window, beta);
                values[index] = saved - h;
                double down = HandLoss(w, rows, eps, hidden, window, beta);
                values[index] = saved;
                double numeric = (up - down) / (2 * h);
                largest = Math.Max(largest, Math.Abs(numeric));
                Assert.Equal(numeric, g![index], 1e-7);
            }

            Assert.True(largest > 1e-4, $"some entry must matter to the loss (largest |d| = {largest})");
        }
    }

    [Fact]
    public void SaturatedLogVariance_KeepsABoundedRestoringKLGradient()
    {
        // logσ² above the ceiling (20) or below the floor (-30): the clamp has zero adjoint there, so a KL routed
        // only through the clamped value gave the coordinate no gradient and it could stay saturated for the rest of
        // training. The KL continues exp(logσ²) by its tangent at the bound, so dKL/dlogσ² = -1/2 (1 - exp(bound)):
        // positive above the ceiling (descent lowers it) and negative below the floor (descent raises it). Sampling
        // still reads the clamped value, so the reconstruction contributes nothing to these coordinates.
        const int window = 3, latent = 2, hidden = 2;
        const double beta = 0.5;
        var model = CreateModel(window, latent, hidden, beta);
        var w = MakeWeights(latent, hidden);
        w.LogVarB = new[] { 25.0, -45.0 };
        SetWeights(model, w);
        double[][] rows = { new[] { 0.5, -0.25, 1.0 }, new[] { -1.2, 0.4, 0.9 } };
        double[][] eps = { new[] { 0.3, -1.1 }, new[] { -0.7, 0.45 } };

        object encoder = GetField(model, "_encoder");
        var logVarBias = Assert.IsType<Tensor<double>>(GetField(encoder, "_logVarBias"));
        Dictionary<Tensor<double>, Tensor<double>> grads;
        Tensor<double> kl;
        using (var tape = new GradientTape<double>())
        {
            var pass = model.Forward(Rows(rows), Rows(eps), window);
            kl = pass.KL;
            for (int r = 0; r < rows.Length; r++)
            {
                Assert.True(pass.LogVar[r, 0] > 20.0, "coordinate 0 is above the ceiling");
                Assert.True(pass.LogVar[r, 1] < -30.0, "coordinate 1 is below the floor");
            }
            grads = tape.ComputeGradients(pass.Loss, sources: new[] { logVarBias });
        }

        Assert.True(grads.TryGetValue(logVarBias, out var g));
        Assert.Equal(beta * -0.5 * (1.0 - Math.Exp(20.0)), g![0], 1e-12 * Math.Exp(20.0));
        Assert.Equal(beta * -0.5 * (1.0 - Math.Exp(-30.0)), g[1], 1e-12);
        Assert.True(g[0] > 0.0 && g[1] < 0.0);
        for (int r = 0; r < rows.Length; r++) Assert.False(double.IsNaN(kl[r]) || double.IsInfinity(kl[r]));
    }

    [Fact]
    public void ChangingWindowSizeAfterConstruction_KeepsScoringWithTheConstructedWidth()
    {
        // The encoder and decoder were built for WindowSize 3. Editing the caller-owned options afterwards made the
        // padded windows 2 wide while the decoder still emitted 3 values; scoring keeps the constructed width, so a
        // two-value input is still zero-padded to three and scored over its two values.
        const int window = 3, latent = 2, hidden = 2;
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = window,
            LatentDim = latent,
            HiddenSize = hidden,
            KLWeight = 0.5,
            Epochs = 1,
            BatchSize = 1
        };
        var model = new LSTMVAE<double>(options);
        var w = MakeWeights(latent, hidden);
        SetWeights(model, w);
        options.WindowSize = 2;

        var full = Hand(w, new[] { 0.8, -0.6, 0.0 }, null, hidden, window);
        double expected = ((0.8 - full.Reconstruction[0]) * (0.8 - full.Reconstruction[0])
            + (-0.6 - full.Reconstruction[1]) * (-0.6 - full.Reconstruction[1])) / 2;
        Assert.Equal(expected, model.PredictSingle(new Vector<double>(new[] { 0.8, -0.6 })), Tolerance);
    }

    [Fact]
    public void EpochLoss_WeightsEachBatchByItsWindows()
    {
        // Batches of 2 and 1 windows with mean losses 1 and 4: three windows of total loss 2·1 + 1·4 = 6, mean 2
        // (the plain mean of the two batch losses, 2.5, gave the last window twice the weight of the others).
        Assert.Equal(2.0, LSTMVAE<double>.EpochLoss(new[] { 2, 1 }, new[] { 1.0, 4.0 }));
        // Equal batches: the plain mean.
        Assert.Equal(2.5, LSTMVAE<double>.EpochLoss(new[] { 3, 3 }, new[] { 1.0, 4.0 }));
        Assert.Equal(0.0, LSTMVAE<double>.EpochLoss(Array.Empty<int>(), Array.Empty<double>()));
    }
}
