using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Enhancement;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// TF-GridNet (Wang et al. 2023). The expected values come from ESPnet's tfgridnet_separator.py in torch (float64), with every
/// parameter set to a formula of its name.
/// </summary>
public class TFGridNetPaperTests
{
    // Every 61st value of [2, 2, 17, 9] for one source, and every 122nd of [2, 4, 17, 9] for two with a stride of 2.
    private static readonly double[] OneSource =
    {
        -0.29587972372401655, 0.07310258452226287, -0.1011984630683487, 1.0190620265337154, -0.4017368730693204, 0.21511530072237248,
        0.40424581292487155, -0.16415627460442328, 0.649698026308135, -0.5123602521709438, 1.7798955125394047,
    };

    private static readonly double[] TwoSources =
    {
        0.31395312284207644, -0.5344085546270663, 1.4932551106351812, 0.5280925935247486, -0.4941525937464477, -0.9441378748171575,
        -0.15174236735911445, 0.5530062323675766, -0.5000572832916199, -0.30019139857636773, -0.6855012604089028,
    };

    private static Tensor<double> Spectra(int s, int sources, int of = 2)
    {
        // The reference numbers [2, 2, 2, 33, 6] and keeps the first sources.
        var x = new Tensor<double>(new[] { 2, 2 * sources, 33, 6 });
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2 * sources; c++)
                for (int k = 0; k < 33; k++)
                    for (int t = 0; t < 6; t++)
                    {
                        double i = (((((b * 2 * of) + c) * 33) + k) * 6) + t;
                        x[b, c, k, t] = Math.Sin((0.31 * i * (s + 1)) + (0.017 * i * i));
                    }

        return x;
    }

    private static TFGridNet<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new TFGridNetOptions
        {
            FftSize = 64, HopLength = 32, EmbeddingDim = 8, NumBlocks = 2, IntraFrameHiddenSize = 6, InterFrameHiddenSize = 6,
            NumAttentionHeads = 2, AttentionDim = 40,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
    }

    private static double[] Weight(string name, int count)
        => BandSplitRNNReference.Weight(name, count, name.EndsWith("gamma") || name == "conv.1.weight");

    private static void Load(TFGridNetNetworkLayer<double> network)
    {
        void Values(Tensor<double> to, double[] values)
        {
            Assert.Equal(to.Length, values.Length);
            values.AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        void Set(Tensor<double> to, params string[] names) => Values(to, names.SelectMany(n => Weight(n, to.Length / names.Length)).ToArray());

        // Torch stacks the input, forget, cell and output gates and has two biases that it adds; LSTMLayer orders them forget,
        // input, cell, output, with one bias.
        void Lstm(LSTMLayer<double> layer, string name, string direction, int input, int units)
        {
            double[] Gates(string kind, int width)
            {
                var values = Weight($"{name}.{kind}_l0{direction}", 4 * units * width);
                return new[] { 1, 0, 2, 3 }.SelectMany(g => values.Skip(g * units * width).Take(units * width)).ToArray();
            }

            layer.SetParameters(new Vector<double>(Gates("weight_ih", input).Concat(Gates("weight_hh", units))
                .Concat(Gates("bias_ih", 1).Zip(Gates("bias_hh", 1), (a, b) => a + b)).ToArray()));
        }

        Set(network.In[0], "conv.0.weight");
        Set(network.In[1], "conv.0.bias");
        Set(network.In[2], "conv.1.weight");
        Set(network.In[3], "conv.1.bias");
        Set(network.Out[0], "deconv.weight");
        Set(network.Out[1], "deconv.bias");
        for (int b = 0; b < network.Blocks.Count; b++)
        {
            var block = network.Blocks[b];
            string at = $"blocks.{b}.";
            int channels = network.In[1].Length, bins = block.Out[3].Length / channels, heads = block.Attention[2].Length / 3;
            string[] paths = { "intra", "inter" };
            for (int p = 0; p < 2; p++)
            {
                int units = block.Deconvolutions[2 * p].Shape[0] / 2, input = channels * block.Deconvolutions[2 * p].Shape[2];
                Lstm(block.Lstms[2 * p], $"{at}{paths[p]}_rnn", "", input, units);
                Lstm(block.Lstms[(2 * p) + 1], $"{at}{paths[p]}_rnn", "_reverse", input, units);
                Set(block.Deconvolutions[2 * p], $"{at}{paths[p]}_linear.weight");
                Set(block.Deconvolutions[(2 * p) + 1], $"{at}{paths[p]}_linear.bias");
            }

            Set(block.Norms[0], at + "intra_norm.gamma", at + "inter_norm.gamma");
            Set(block.Norms[1], at + "intra_norm.beta", at + "inter_norm.beta");
            string[] parts = { "0.weight", "0.bias", "1.weight", "2.gamma", "2.beta" };
            for (int k = 0; k < parts.Length; k++)
            {
                int each = new[] { channels, 1, 0, bins, bins }[k];
                Values(block.Attention[k], new[] { "Q", "K", "V" }.SelectMany(kind => Enumerable.Range(0, heads).SelectMany(h =>
                    Weight($"{at}attn_conv_{kind}_{h}.{parts[k]}", k == 2 ? 1 : each * (kind == "V" ? channels / heads : block.QueryChannels)))).ToArray());
                Set(block.Out[k], $"{at}attn_concat_proj.{parts[k]}");
            }
        }
    }

    private static T[][] Snapshot<T>(TFGridNetNetworkLayer<T> network)
        => network.In.Concat(network.Out).Concat(network.Blocks.SelectMany(b => b.Deconvolutions.Concat(b.Norms).Concat(b.Attention).Concat(b.Out)))
            .Select(t => t.ToArray()).Concat(network.Blocks.SelectMany(b => b.Lstms).Select(l => l.GetParameters().ToArray())).ToArray();

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    public void Network_MatchesTheReference(int sources, int stride)
    {
        var network = new TFGridNetNetworkLayer<double>(17, sources, 8, 2, 6, 6, 2, 40, 4, stride);
        network.SetTrainingMode(false);
        var input = FRCRNPaperTests.Filled(17, 9, (b, c, k, t) => Math.Sin((0.3 * t * (b + 1)) + (0.7 * c) + (0.21 * k)) + (0.2 * Math.Cos((1.3 * t * (c + 1)) - (0.4 * k))));
        network.Forward(input);   // sizes the lazy layers
        Load(network);

        var output = network.Forward(input);

        Assert.Equal(new[] { 2, 2 * sources, 17, 9 }, output.Shape.ToArray());
        var values = output.ToArray();
        var expected = sources == 1 ? OneSource : TwoSources;
        for (int k = 0; k < expected.Length; k++) Assert.InRange(values[k * 61 * sources] - expected[k], -1e-7, 1e-7);
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        Assert.Equal(22.86121429653997, new SourceRatioLoss<double>(64, 32, 1).ComputeTapeLoss(Spectra(0, 1), Spectra(1, 1)).ToArray()[0], 7);
        Assert.Equal(23.162211229096897, new SourceRatioLoss<double>(64, 32, 2).ComputeTapeLoss(Spectra(0, 2), Spectra(1, 2)).ToArray()[0], 7);

        // The sources in the other order, slightly changed.
        var estimate = Spectra(0, 2);
        var change = Spectra(1, 2);
        var target = new Tensor<double>(estimate.Shape.ToArray());
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 4; c++)
                for (int k = 0; k < 33; k++)
                    for (int t = 0; t < 6; t++) target[b, c, k, t] = estimate[b, (c + 2) % 4, k, t] + (0.1 * change[b, c, k, t]);
        Assert.Equal(-19.973995474158095, new SourceRatioLoss<double>(64, 32, 2).ComputeTapeLoss(estimate, target).ToArray()[0], 7);
    }

    [Fact]
    public void DefaultNetwork_HasTheReferenceSize()
    {
        var o = new TFGridNetOptions();
        Assert.Equal((512, 128, 257, 48, 6, 192, 192, 4, 512, 4, 1), (o.FftSize, o.HopLength, o.NumFreqBins, o.EmbeddingDim, o.NumBlocks,
            o.IntraFrameHiddenSize, o.InterFrameHiddenSize, o.NumAttentionHeads, o.AttentionDim, o.WindowSize, o.WindowStride));
        var network = new TFGridNetNetworkLayer<float>(o.NumFreqBins, o.NumSources, o.EmbeddingDim, o.NumBlocks, o.IntraFrameHiddenSize,
            o.InterFrameHiddenSize, o.NumAttentionHeads, o.AttentionDim, o.WindowSize, o.WindowStride);
        network.SetTrainingMode(false);
        network.Forward(new Tensor<float>(new[] { 1, 2, 257, 1 }));

        // Torch's LSTMs have a second bias per gate, which it adds to the first.
        const long SecondBiases = 6 * 4 * 4 * 192;
        Assert.Equal(8381504 - SecondBiases, Snapshot(network).Sum(t => (long)t.Length));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int sources)
    {
        using var model = Create(("NumSources", sources), ("Seed", 3));
        var input = Spectra(0, 1);
        model.Predict(input);
        var network = Assert.IsType<TFGridNetNetworkLayer<double>>(Assert.Single(model.Layers));
        var before = Snapshot(network);

        for (int i = 0; i < 3; i++) model.Train(input, Spectra(1, sources));

        var after = Snapshot(network);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Enhanced(params (string Option, object Value)[] changes)
        {
            using var model = Create(changes.Append(("Seed", (object)5)).ToArray());
            var clean = model.Enhance(BandSplitRNNReference.Recording(405));
            Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
            // Frames are centered, so the first sample is inside a window.
            Assert.NotEqual(0, clean[0]);
            return clean.ToArray();
        }

        var expected = Enhanced();
        Assert.Equal(expected, Enhanced());
        Assert.NotEqual(expected, Enhanced(("HopLength", 16)));
    }

    [Fact]
    public void Levels_BelongToEachRecording()
    {
        using var model = Create();
        var loud = Spectra(0, 1);
        var one = model.Predict(loud).ToArray();
        for (int c = 0; c < 2; c++)
            for (int k = 0; k < 33; k++)
                for (int t = 0; t < 6; t++)
                {
                    loud[0, c, k, t] *= 10;
                    loud[1, c, k, t] = 0;
                }

        var scaled = model.Predict(loud).ToArray();
        for (int i = 0; i < one.Length / 2; i += 7) Assert.Equal(10 * one[i], scaled[i], 8);
        Assert.All(scaled.Skip(one.Length / 2), v => Assert.Equal(0, v));
    }

    [Fact]
    public void StrengthAndNoiseProfile_ChangeTheResult()
    {
        using var model = Create();
        SpectrumEnhancerSizes.AssertStrengthAndProfile(model);
    }

    [Fact]
    public void Clone_KeepsSizesThatFollowOtherOptions()
    {
        var copy = Assert.IsType<TFGridNetOptions>(AiDotNet.Models.CloneEngine.CopyConfiguration(new TFGridNetOptions { FftSize = 64 }));
        copy.FftSize = 128;
        Assert.Equal(65, copy.NumFreqBins);
    }

    [Fact]
    public void SampleRate_SetsHowMuchAStreamRemembers()
    {
        double[] Second(int rate)
        {
            using var model = Create(("Seed", 5), ("SampleRate", rate));
            var recording = BandSplitRNNReference.Recording(2400).ToArray();
            Tensor<double> Part(int start) => new(recording.Skip(start).Take(1200).ToArray(), new[] { 1200 });
            model.ProcessChunk(Part(0));
            return model.ProcessChunk(Part(1200)).ToArray();
        }

        var (brief, whole) = (Second(40), Second(16000));
        Assert.Equal(1200, whole.Length);
        Assert.Equal(1200, brief.Length);
        Assert.NotEqual(whole, brief);
    }

    [Fact]
    public void EnhancementStrength_MixesTheRecordingIn()
    {
        var recording = BandSplitRNNReference.Recording(405);
        double[] Enhanced(double strength)
        {
            using var model = Create(("Seed", 5), ("EnhancementStrength", strength));
            return model.Enhance(recording).ToArray();
        }

        var (none, half, full) = (Enhanced(0), Enhanced(0.5), Enhanced(1));
        for (int n = 0; n < 405; n++)
        {
            Assert.Equal(recording[n], none[n], 12);
            Assert.Equal((recording[n] + full[n]) / 2, half[n], 12);
        }

        Assert.NotEqual(none, full);
    }
}
