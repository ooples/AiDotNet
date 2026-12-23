using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>The H / ASP speaker encoder against its paper (Heo et al. 2020, arXiv:2009.14153).</summary>
public class ResNetSpeakerEncoderTests
{
    private static ResNetSpeakerEncoderConfiguration Small() => new()
    {
        FftSize = 64, WindowSize = 50, HopSize = 20, MelChannels = 8, Channels = new[] { 2, 3, 4, 5 }, Blocks = new[] { 1, 1, 1, 1 },
        AttentionChannels = 4, EmbeddingDim = 6,
    };

    private static ResNetSpeakerEncoder<double> Create(ResNetSpeakerEncoderConfiguration c) => new(AiDotNetEngine.Current, c);

    private static Tensor<double> Wave(int batch, int samples)
    {
        var x = new Tensor<double>(new[] { batch, samples });
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < samples; i++) x[b, i] = Math.Sin(0.11 * (b + 1) * i) + 0.3 * Math.Cos(0.37 * i + b);
        return x;
    }

    [Fact]
    public void Defaults_HaveTheNumberOfParametersThePaperGives()
    {
        var c = new ResNetSpeakerEncoderConfiguration();
        Assert.Equal(0.025 * 16000, c.WindowSize);
        Assert.Equal(0.010 * 16000, c.HopSize);
        // Table 1: 256 channels of 8 bands flatten to 2048.
        Assert.Equal(2048, c.Channels[3] * c.PooledBands);
        // §2.2: 8.0 million. Convolutions carry an unused gain and bias tensor, so count by hand from Table 1.
        long Conv(long i, long o, long k) => i * o * k * k;
        long total = Conv(1, 32, 3) + 2 * 32, width = 32;
        for (int s = 0; s < 4; s++)
            for (int b = 0; b < c.Blocks[s]; b++)
            {
                long o = c.Channels[s];
                total += Conv(width, o, 3) + Conv(o, o, 3) + 4 * o;
                if (width != o) total += Conv(width, o, 1) + 2 * o;
                width = o;
            }
        total += (2048 + 1) * c.AttentionChannels + (c.AttentionChannels + 1) * 2048 + (4096 + 1) * 512;
        Assert.InRange(total, 7_900_000, 8_050_000);
    }

    [Fact]
    public void LogMel_IsNormalizedPerBand()
    {
        var encoder = Create(Small());
        var bands = encoder.LogMel(Wave(2, 450));
        Assert.Equal(new[] { 2, 8, 21 }, bands.Shape.ToArray());
        for (int b = 0; b < 2; b++)
            for (int m = 0; m < 8; m++)
            {
                var row = Enumerable.Range(0, 21).Select(f => bands[b, m, f]).ToArray();
                Assert.Equal(0.0, row.Average(), 8);
                Assert.InRange(row.Average(v => v * v), 0.0, 1.0);
            }
    }

    [Fact]
    public void LogMel_IgnoresLoudness()
    {
        var encoder = Create(Small());
        var quiet = Wave(1, 450);
        var loud = AiDotNetEngine.Current.TensorMultiplyScalar(quiet, 100.0);
        var louder = AiDotNetEngine.Current.TensorMultiplyScalar(quiet, 1000.0);
        // Log bands shift by a constant, which the normalization removes (up to the 1e-6 floor).
        var a = encoder.LogMel(loud).ToArray();
        var b = encoder.LogMel(louder).ToArray();
        for (int i = 0; i < a.Length; i++) Assert.Equal(a[i], b[i], 3);
    }

    [Fact]
    public void Pool_IsTheWeightedMeanAndDeviation()
    {
        var encoder = Create(Small());
        var x = new Tensor<double>(new[] { 1.0, 3.0, 8.0 }, new[] { 1, 1, 3 });
        var w = new Tensor<double>(new[] { 0.5, 0.25, 0.25 }, new[] { 1, 1, 3 });
        var pooled = encoder.Pool(x, w);
        double mean = 0.5 + 0.75 + 2.0, variance = 0.5 + 0.25 * 9 + 0.25 * 64 - mean * mean;
        Assert.Equal(mean, pooled[0, 0], 9);
        Assert.Equal(Math.Sqrt(variance), pooled[0, 1], 6);
    }

    [Fact]
    public void Embedding_DoesNotDependOnTheRestOfTheBatch()
    {
        var encoder = Create(Small());
        var both = encoder.Forward(Wave(2, 450));
        Assert.Equal(new[] { 2, 6 }, both.Shape.ToArray());
        var first = encoder.Forward(Wave(1, 450));
        for (int i = 0; i < 6; i++) Assert.Equal(first[0, i], both[0, i], 8);
    }

    [Fact]
    public void FrozenEncoder_HasNothingToTrain_ButPassesTheGradientToTheWaveform()
    {
        var engine = AiDotNetEngine.Current;
        var encoder = Create(Small());
        encoder.Frozen = true;
        encoder.SetTrainingMode(true);
        Assert.Empty(encoder.TrainableLayers);
        var wave = Wave(1, 250);
        Tensor<double> gradient;
        using (var tape = new GradientTape<double>())
        {
            var y = encoder.Forward(wave);
            var loss = engine.ReduceSum(engine.TensorMultiply(y, y), null);
            gradient = tape.ComputeGradients(loss, new[] { wave })[wave];
        }
        double Loss(Tensor<double> x) => encoder.Forward(x).ToArray().Sum(v => v * v);
        const double h = 1e-5;
        foreach (int i in new[] { 3, 77, 140, 201 })
        {
            var up = wave.Clone();
            var down = wave.Clone();
            up[0, i] += h;
            down[0, i] -= h;
            double numeric = (Loss(up) - Loss(down)) / (2 * h);
            Assert.True(Math.Abs(numeric - gradient[0, i]) <= 1e-4 * Math.Max(1.0, Math.Abs(numeric)), $"sample {i}: {numeric} vs {gradient[0, i]}");
        }
    }
}
