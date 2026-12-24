using AiDotNet.Audio.Speaker;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

/// <summary>
/// Manual test scaffold for WavLMSpeaker (Chen et al. 2022, "WavLM: Large-Scale
/// Self-Supervised Pre-Training for Full Stack Speech Processing",
/// arXiv:2110.13900) speaker-embedding head. The auto-generator is told to skip
/// WavLMSpeaker (<c>ExcludedClassNames</c>) so this hand-written scaffold is
/// authoritative.
/// </summary>
/// <remarks>
/// <b>Why a reduced-scale config:</b> WavLMSpeaker's production defaults are a
/// 12-layer / 768-dim / 3072-FFN transformer encoder — a WavLM-base-scale model
/// whose forward+backward+optimizer step, times the training invariants'
/// iterations, exceeds the 120/180s CI budget on CPU. These invariants validate
/// the <i>architecture's code paths</i> (feature encoder, transformer stack,
/// attentive-stat pooling, embedding projection, deterministic inference,
/// backprop, optimizer step, clone) — not paper-scale numerical behaviour. A
/// 2-layer / 64-dim config exercises every path in seconds while keeping the
/// architecture faithful.
/// </remarks>
public class WavLMSpeakerTests : SpeakerRecognitionTestBase
{
    protected override int[] InputShape => [6400];

    protected override INeuralNetworkModel<double> CreateNetwork()
    {
        var options = new WavLMSpeakerOptions
        {
            HiddenDim = 32,
            NumLayers = 2,
            NumAttentionHeads = 4,
            FeedForwardDim = 64,
            FeatureEncoderDim = 16,
            EmbeddingDim = 16,
            DelayWidths = [16, 16, 16, 16, 24],
            DropoutRate = 0.0,
            LayerDropRate = 0.0,
            MaskTimeProbability = 0.0,
        };
        var architecture = new NeuralNetworkArchitecture<double>(
            inputFeatures: 1, outputSize: options.EmbeddingDim);
        return new WavLMSpeaker<double>(architecture, options);
    }

    /// <summary>
    /// The base test expects ten times the input to change the output. The first convolution has no bias and a group norm follows it, so the
    /// volume cancels: a louder recording of a voice has the same embedding, and another recording has a different one.
    /// </summary>
    [Fact(Timeout = 120000)]
    public override async Task ScaledInput_ShouldChangeOutput()
    {
        await Task.Yield();
        using var network = (WavLMSpeaker<double>)CreateNetwork();
        Tensor<double> Audio(double volume, double pitch) => new(Enumerable.Range(0, 6400).Select(t => volume * Math.Sin(pitch * t)).ToArray(), [6400]);
        double[] voice = network.ExtractEmbedding(Audio(1, 0.05)).ToArray(), loud = network.ExtractEmbedding(Audio(10, 0.05)).ToArray(),
            other = network.ExtractEmbedding(Audio(1, 0.4)).ToArray();
        double Distance(double[] a) => a.Zip(voice, (x, y) => Math.Abs(x - y)).Max();
        Assert.True(Distance(loud) < 1e-3, $"volume moved the embedding by {Distance(loud)}");
        Assert.True(Distance(other) > 10 * Distance(loud), $"other audio moved it by {Distance(other)}, volume by {Distance(loud)}");
    }
}
