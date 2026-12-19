using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Audio.Speaker;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio.Speaker;

/// <summary>
/// The x-vector extractor (Snyder et al. 2018): Table 1's TDNN with statistics pooling, and training through the softmax
/// over speakers (#2397).
/// </summary>
public class XVectorPaperTests
{
    private static Tensor<double> Voice(int samples, double pitch)
    {
        var audio = new Tensor<double>(new[] { samples });
        for (int i = 0; i < samples; i++)
        {
            double t = i / 16000.0;
            audio[i] = 0.4 * Math.Sin(2 * Math.PI * pitch * t) + 0.2 * Math.Sin(2 * Math.PI * 2 * pitch * t) + 0.1 * Math.Sin(2 * Math.PI * 3.3 * pitch * t);
        }
        return audio;
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreTableOne()
    {
        await Task.Yield();
        var o = new SpeakerEmbeddingOptions();
        // 512-unit frame layers, 1500-unit pooled layer, 512-dimensional x-vectors, 24 filterbanks, 3-second mean normalization.
        Assert.Equal((512, 1500, 512, 24, 300), (o.HiddenDim, o.PoolingDim, o.EmbeddingDimension, o.NumMfcc, o.NormalizationWindowFrames));
    }

    [Fact(Timeout = 300000)]
    public async Task SpeakerSoftmaxTraining_SeparatesTwoSpeakers()
    {
        await Task.Yield();
        var options = new SpeakerEmbeddingOptions { HiddenDim = 16, PoolingDim = 24, EmbeddingDimension = 8, NumTrainingSpeakers = 2, Seed = 3 };
        var model = new SpeakerEmbeddingExtractor<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 8, outputSize: 8), options: options);
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var low = Voice(8000, 120);
        var high = Voice(8000, 230);
        // Table 1's TDNN consumes 14 frames of context; the pooled statistics are twice the 24-unit layer.
        Assert.Equal(48, network.Segment6.GetInputShape()[^1]);
        // A minibatch of several utterances per speaker, as the paper trains. With one utterance per speaker the
        // segment-level batch normalization sees two values per unit and maps each to +-1 by the sign of their
        // difference alone: the training objective then carries no gradient to the layers below it.
        double[] pitches = { 120, 128, 136, 144, 220, 232, 244, 256 };
        var features = pitches.Select(p => network.Features(Voice(8000, p))).ToArray();
        int frames = features[0].Shape[0], bins = features[0].Shape[1];
        var batch = new Tensor<double>(new[] { pitches.Length, frames, bins });
        var targetValues = new double[pitches.Length * 2];
        for (int u = 0; u < pitches.Length; u++)
        {
            for (int t = 0; t < frames; t++)
                for (int b = 0; b < bins; b++) batch[u, t, b] = features[u][t, b];
            targetValues[u * 2 + (u < pitches.Length / 2 ? 0 : 1)] = 1.0;
        }
        double Loss()
        {
            var logits = network.SpeakerLogits(network.Embed(batch, training: false));
            double total = 0;
            for (int r = 0; r < pitches.Length; r++)
            {
                int speaker = r < pitches.Length / 2 ? 0 : 1;
                double max = Math.Max(logits[r, 0], logits[r, 1]), sum = Math.Exp(logits[r, 0] - max) + Math.Exp(logits[r, 1] - max);
                total -= logits[r, speaker] - max - Math.Log(sum);
            }
            return total / pitches.Length;
        }
        double before = Loss();
        var targets = new Tensor<double>(new[] { pitches.Length, 2 }, new Vector<double>(targetValues));
        for (int step = 0; step < 50; step++) model.Train(batch, targets);
        Assert.True(Loss() < 0.5 * before, $"speaker cross-entropy {before} -> {Loss()}");
        var a = model.Extract(low).Vector;
        var c = model.Extract(high).Vector;
        Assert.Equal(8, a.Length);
        Assert.True(a.Zip(c, (x, y) => Math.Abs(x - y)).Sum() > 1e-3);
    }
}
