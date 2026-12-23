using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.EndToEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>The batched form of the H / ASP speaker encoder.</summary>
public class HaspSpeakerEncoderBatchTests
{
    private static Tensor<double> Waves(int batch, int samples)
    {
        var x = new Tensor<double>(new[] { batch, samples });
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < samples; i++) x[b, i] = Math.Sin(0.013 * (b + 1) * i) + 0.2 * Math.Cos(0.07 * i + b);
        return x;
    }

    [Fact]
    public void EmbedBatch_GivesEachRowsEmbedding()
    {
        var engine = AiDotNetEngine.Current;
        var encoder = new HaspSpeakerEncoder<double>(engine, 8, new[] { 8, 8, 8, 8 });
        var waves = Waves(3, 1600);
        var batch = encoder.EmbedBatch(waves);
        Assert.Equal(new[] { 3, 8 }, batch.Shape.ToArray());
        for (int b = 0; b < 3; b++)
        {
            var row = new Tensor<double>(new[] { 1600 });
            for (int i = 0; i < 1600; i++) row[i] = waves[b, i];
            var single = encoder.Embed(row);
            for (int j = 0; j < 8; j++) Assert.Equal(single[j], batch[b, j], 10);
        }
    }

    [Fact]
    public void EmbedBatch_PassesTheGradientToTheWaveforms()
    {
        var engine = AiDotNetEngine.Current;
        var encoder = new HaspSpeakerEncoder<double>(engine, 8, new[] { 8, 8, 8, 8 });
        var waves = Waves(2, 1600);
        var direction = new Tensor<double>(new[] { 2, 8 });
        for (int i = 0; i < direction.Length; i++) direction[i] = Math.Cos(1.3 * i);
        double Loss(Tensor<double> x) => engine.ReduceSum(engine.TensorMultiply(encoder.EmbedBatch(x), direction), null)[0];
        Tensor<double> gradient;
        using (var tape = new GradientTape<double>())
        {
            var loss = engine.ReduceSum(engine.TensorMultiply(encoder.EmbedBatch(waves), direction), null);
            gradient = tape.ComputeGradients(loss, new[] { waves })[waves];
        }
        const double h = 1e-5;
        foreach (var (b, i) in new[] { (0, 100), (1, 801), (1, 1500) })
        {
            var up = waves.Clone();
            var down = waves.Clone();
            up[b, i] += h;
            down[b, i] -= h;
            double numeric = (Loss(up) - Loss(down)) / (2 * h);
            Assert.True(Math.Abs(numeric - gradient[b, i]) <= 1e-4 * Math.Max(1.0, Math.Abs(numeric)), $"[{b}, {i}]: {numeric} vs {gradient[b, i]}");
        }
    }
}
