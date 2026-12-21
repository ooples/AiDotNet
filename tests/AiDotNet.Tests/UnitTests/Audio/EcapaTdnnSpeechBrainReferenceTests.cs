using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Audio;

/// <summary>
/// The SpeechBrain-layout ECAPA-TDNN encoder against speechbrain's own <c>ECAPA_TDNN</c> with the same weights. Its
/// Conv1d pads "same" by reflection, so a zero-padded encoder differs at the first and last frames of every
/// convolution with a kernel wider than one.
/// </summary>
public class EcapaTdnnSpeechBrainReferenceTests
{
    // speechbrain 1.1.2, torch 2.16 (float64, eval):
    //   ECAPA_TDNN(input_size=8, lin_neurons=12, channels=[16, 16, 16, 16, 48], kernel_sizes=[5, 3, 3, 3, 1],
    //              dilations=[1, 2, 3, 4, 1], attention_channels=8, res2net_scale=4, se_channels=8, global_context=True)
    //   every floating state-dict entry set to Weight(name, i) below, input Feature(t, f) as [1, 20, 8], m(x).flatten().
    // The same model with zero padding gives an embedding up to 0.048 away.
    private static readonly double[] Expected =
    {
        3.5090131845508865, -1.4309080162140384, 0.02872805811586593, 2.398326817343194, -3.9670633025744024,
        5.42964373809248, -7.29806853804494, 7.825917212180921, -8.8349696073369, 9.255144071378565,
        -8.715576890423382, 8.778333689271737,
    };

    private const int Frames = 20;
    private const int Mels = 8;

    private static double Phase(string name)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        return (h % 10007) * 0.001;
    }

    private static double[] Weight(string name, int[] shape)
    {
        int n = 1;
        foreach (int d in shape) n *= d;
        double p = Phase(name);
        var values = new double[n];
        for (int i = 0; i < n; i++)
        {
            double s = Math.Sin(p + (0.7548776662466927 * i));
            values[i] = name.EndsWith("running_var", StringComparison.Ordinal) ? 0.75 + (0.25 * s)
                : name.EndsWith("running_mean", StringComparison.Ordinal) ? 0.1 * s
                : name.EndsWith("norm.weight", StringComparison.Ordinal) ? 1.0 + (0.2 * s)
                : 0.3 * s;
        }

        return values;
    }

    private static double Feature(int t, int f) => (0.5 * Math.Sin((0.3 * t) + (0.7 * f))) + (0.1 * Math.Cos(1.3 * t * (f + 1)));

    [Fact]
    public void Embedding_MatchesSpeechBrainEcapaTdnn()
    {
        var backbone = new EcapaTdnnBackbone<double>(
            channels: new[] { 16, 16, 16, 16, 48 },
            kernelSizes: new[] { 5, 3, 3, 3, 1 },
            dilations: new[] { 1, 2, 3, 4, 1 },
            res2NetScale: 4,
            seChannels: 8,
            attentionChannels: 8,
            embeddingDimension: 12);
        backbone.LoadSpeechBrainWeights(TorchTensorSource.From((name, shape) => Weight(name, shape)), Mels);

        var features = new Tensor<double>(new[] { 1, Mels, Frames });   // channel-first [B, F, T]
        for (int f = 0; f < Mels; f++)
            for (int t = 0; t < Frames; t++)
                features[0, f, t] = Feature(t, f);

        var embedding = backbone.Forward(features).ToArray();

        Assert.Equal(Expected.Length, embedding.Length);
        double worst = 0;
        for (int i = 0; i < Expected.Length; i++) worst = Math.Max(worst, Math.Abs(embedding[i] - Expected[i]));
        Assert.True(worst < 1e-9, $"embedding differs from speechbrain's by {worst:G3}");
    }

    [Fact]
    public void LoadSpeechBrainWeights_ProbesWithEnoughFramesForAWideDilation()
    {
        // A dilation of 8 with kernel 3 reflects 8 frames, which needs at least 9; the shape probe used a fixed 8.
        var backbone = new EcapaTdnnBackbone<double>(
            channels: new[] { 16, 16, 16, 16, 48 }, kernelSizes: new[] { 5, 3, 3, 3, 1 }, dilations: new[] { 1, 2, 3, 8, 1 },
            res2NetScale: 4, seChannels: 8, attentionChannels: 8, embeddingDimension: 12);
        Assert.Equal(9, EcapaTdnnBackbone<double>.MinimumFrames(new[] { 5, 3, 3, 3, 1 }, new[] { 1, 2, 3, 8, 1 }));
        backbone.LoadSpeechBrainWeights(TorchTensorSource.From((name, shape) => Weight(name, shape)), Mels);
        Assert.Equal(12, backbone.Forward(new Tensor<double>(new[] { 1, Mels, Frames })).Length);
    }

    [Fact]
    public void BindTo_AcceptsAGraphSavedWithZeroSamePadding()
    {
        // Graphs saved before the SpeechBrain layout reflected its padding hold convolutions that zero-pad themselves
        // by dilation * (kernel - 1) / 2. They still bind, and keep that padding rather than gaining reflection too
        // (which would lengthen the time axis and break the residual additions).
        var backbone = new EcapaTdnnBackbone<double>(
            channels: new[] { 16, 16, 16, 16, 48 }, kernelSizes: new[] { 5, 3, 3, 3, 1 }, dilations: new[] { 1, 2, 3, 4, 1 },
            res2NetScale: 4, seChannels: 8, attentionChannels: 8, embeddingDimension: 12);
        var legacy = new List<ILayer<double>>();
        foreach (var layer in backbone.Layers)
        {
            if (layer is Conv1DLayer<double> conv && conv.GetMetadata()["Padding"] == "0")
            {
                var meta = conv.GetMetadata();
                int kernel = int.Parse(meta["KernelSize"], CultureInfo.InvariantCulture);
                int dilation = int.Parse(meta["Dilation"], CultureInfo.InvariantCulture);
                legacy.Add(new Conv1DLayer<double>(int.Parse(meta["OutputChannels"], CultureInfo.InvariantCulture), kernel, dilation: dilation));
            }
            else
            {
                legacy.Add(layer);
            }
        }

        Assert.Contains(legacy, l => l is Conv1DLayer<double> c && c.GetMetadata()["Padding"] != "0");
        backbone.BindTo(legacy);
        var embedding = backbone.Forward(new Tensor<double>(new[] { 1, Mels, Frames })).ToArray();
        Assert.Equal(12, embedding.Length);
        Assert.All(embedding, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }
}
