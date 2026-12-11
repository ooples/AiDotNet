using System;
using System.Reflection;
using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact-answer tests for <see cref="LSTMVAE{T}"/> (issue #2809). No reference library in the fixture venv
/// implements the LSTM-VAE anomaly detector, so its anomaly score (the mean squared reconstruction error of the
/// deterministic, mean-latent reconstruction) is checked against a hand computation:
/// h = tanh(We·x + be), μ = Wμ·h + bμ, g = tanh(Wd·μ + bd), x̂ = Wo·g + bo, score = Σ(x − x̂)² / n.
/// </summary>
/// <remarks>
/// The weights are written into the encoder/decoder tensors by field name (as LSTMVAETests does), so the test does
/// not depend on the flat parameter order; a third check copies them to a fresh model through
/// GetParameters/SetParameters. The log-variance head is given non-zero weights to show scoring never samples.
/// Tolerance 1e-10: a handful of O(1) products, sums and tanh per value.
/// </remarks>
public class LSTMVAEExactAnswerTests
{
    private const int Window = 4;
    private const int Latent = 2;
    private const int Hidden = 3;
    private const double Tolerance = 1e-10;

    private static LSTMVAE<double> CreateModel() => new(new LSTMVAEOptions<double>
    {
        WindowSize = Window,
        LatentDim = Latent,
        HiddenSize = Hidden,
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
                m[i * cols + j] = a * (i + 1) + b * (j + 1) + c * (i + 1) * (j + 1) - 0.3;
        return m;
    }

    private static readonly double[] EncW = Pattern(Hidden, Window, 0.1, -0.15, 0.05);
    private static readonly double[] EncB = { 0.05, -0.1, 0.2 };
    private static readonly double[] MeanW = Pattern(Latent, Hidden, 0.4, -0.2, 0.1);
    private static readonly double[] MeanB = { 0.1, -0.05 };
    private static readonly double[] DecW = Pattern(Hidden, Latent, -0.3, 0.25, 0.2);
    private static readonly double[] DecB = { 0.0, 0.15, -0.1 };
    private static readonly double[] OutW = Pattern(Window, Hidden, 0.2, 0.1, -0.12);
    private static readonly double[] OutB = { 0.3, -0.2, 0.1, 0.4 };

    private static void SetWeights(LSTMVAE<double> model, bool zeroNetwork)
    {
        object encoder = GetField(model, "_encoder");
        object decoder = GetField(model, "_decoder");
        Fill(encoder, "_weights", zeroNetwork ? new double[Hidden * Window] : EncW);
        Fill(encoder, "_bias", zeroNetwork ? new double[Hidden] : EncB);
        Fill(encoder, "_meanWeights", zeroNetwork ? new double[Latent * Hidden] : MeanW);
        Fill(encoder, "_meanBias", zeroNetwork ? new double[Latent] : MeanB);
        // Large log-variance weights: a sampled latent would visibly move the score.
        Fill(encoder, "_logVarWeights", Pattern(Latent, Hidden, 1.0, 1.0, 1.0));
        Fill(encoder, "_logVarBias", new[] { 2.0, 2.0 });
        Fill(decoder, "_weights", zeroNetwork ? new double[Hidden * Latent] : DecW);
        Fill(decoder, "_bias", zeroNetwork ? new double[Hidden] : DecB);
        Fill(decoder, "_outputWeights", zeroNetwork ? new double[Window * Hidden] : OutW);
        Fill(decoder, "_outputBias", OutB);
    }

    private static double[] Affine(double[] w, double[] b, double[] x, bool tanh)
    {
        var y = new double[b.Length];
        for (int i = 0; i < b.Length; i++)
        {
            double s = b[i];
            for (int j = 0; j < x.Length; j++) s += w[i * x.Length + j] * x[j];
            y[i] = tanh ? Math.Tanh(s) : s;
        }
        return y;
    }

    private static double HandScore(double[] x)
    {
        var h = Affine(EncW, EncB, x, tanh: true);
        var mu = Affine(MeanW, MeanB, h, tanh: false);
        var g = Affine(DecW, DecB, mu, tanh: true);
        var xHat = Affine(OutW, OutB, g, tanh: false);
        double sum = 0;
        for (int i = 0; i < Window; i++) sum += (x[i] - xHat[i]) * (x[i] - xHat[i]);
        return sum / Window;
    }

    [Fact]
    public void Score_ZeroNetwork_IsMeanSquaredDistanceToOutputBias()
    {
        // Every weight and hidden bias zero: tanh(0) = 0, so the reconstruction is the output bias exactly.
        var model = CreateModel();
        SetWeights(model, zeroNetwork: true);

        var x = new[] { 1.0, -0.5, 0.25, 2.0 };
        double expected = 0;
        for (int i = 0; i < Window; i++) expected += (x[i] - OutB[i]) * (x[i] - OutB[i]);
        expected /= Window; // (0.49 + 0.09 + 0.0225 + 2.56) / 4 = 0.790625

        Assert.Equal(0.790625, expected, 1e-15);
        Assert.Equal(expected, model.PredictSingle(new Vector<double>(x)), Tolerance);
    }

    [Fact]
    public void Score_KnownWeights_MatchesHandComputedMeanLatentReconstruction()
    {
        var model = CreateModel();
        SetWeights(model, zeroNetwork: false);

        var x1 = new[] { 1.0, -0.5, 0.25, 2.0 };
        var x2 = new[] { -1.2, 0.4, 0.9, -0.1 };
        double expected1 = HandScore(x1);
        double expected2 = HandScore(x2);

        Assert.Equal(expected1, model.PredictSingle(new Vector<double>(x1)), Tolerance);
        Assert.Equal(expected2, model.PredictSingle(new Vector<double>(x2)), Tolerance);
        // Deterministic: scoring the same window twice gives the same value (no latent sampling).
        Assert.Equal(model.PredictSingle(new Vector<double>(x1)), model.PredictSingle(new Vector<double>(x1)));

        var scores = model.ComputeAnomalyScores(new Matrix<double>(new[,]
        {
            { x1[0], x1[1], x1[2], x1[3] },
            { x2[0], x2[1], x2[2], x2[3] }
        }));
        Assert.Equal(expected1, scores[0], Tolerance);
        Assert.Equal(expected2, scores[1], Tolerance);
    }

    [Fact]
    public void SetParameters_CopiedKnownWeights_GiveTheSameHandComputedScore()
    {
        var source = CreateModel();
        SetWeights(source, zeroNetwork: false);

        var target = CreateModel();
        target.SetParameters(source.GetParameters());

        var x = new[] { 0.6, -0.9, 1.4, 0.2 };
        Assert.Equal(HandScore(x), target.PredictSingle(new Vector<double>(x)), Tolerance);
    }
}
