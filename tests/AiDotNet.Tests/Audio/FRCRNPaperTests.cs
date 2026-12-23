using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Audio.Enhancement;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// FRCRN (Zhao et al. 2022). The expected values come from the authors' code, github.com/modelscope/ClearerVoice-Studio, in torch
/// (float64) with 8 channels and every parameter set to a formula of its name.
/// </summary>
public class FRCRNPaperTests
{
    // Every 521st value of [2, 2, 321, 4].
    private static readonly double[] Expected =
    {
        0.03952227292821151, 0.0069001990384252405, -0.03255099388810371, -0.02364241475525869, 0.02799070613070218,
        0.028607046975598585, -0.058210230244531556, 0.06570981515748646, -0.030116500696430456, 0.043142636366852755,
    };

    internal static Tensor<double> Filled(int bins, int frames, Func<int, int, int, int, double> value)
    {
        var x = new Tensor<double>(new[] { 2, 2, bins, frames });
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++)
                for (int k = 0; k < bins; k++)
                    for (int t = 0; t < frames; t++) x[b, c, k, t] = value(b, c, k, t);
        return x;
    }

    private static Tensor<double> Mixture(int bins, int frames = 4) => Filled(bins, frames,
        (b, c, k, t) => Math.Sin((0.3 * t * (b + 1)) + (0.7 * c) + (0.21 * k)) + (0.2 * Math.Cos((1.3 * t * (c + 1)) - (0.4 * k))));

    private static Tensor<double> Spectra(int s) => Filled(321, 6, (b, c, k, t) =>
    {
        double i = (((((b * 2) + c) * 321) + k) * 6) + t;
        return Math.Sin((0.31 * i * (s + 1)) + (0.017 * i * i));
    });

    private static FRCRN<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new FRCRNOptions { EncoderChannels = 8, LstmHiddenSize = 8 }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
    }

    private static FRCRNNetworkLayer<double> Network(AudioNeuralNetworkBase<double> model) => Assert.IsType<FRCRNNetworkLayer<double>>(Assert.Single(model.Layers));

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch parameter by name, size and
    /// whether it has one dimension.</summary>
    internal static void Load(FRCRNNetworkLayer<double> network, Func<string, int, bool, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length, to.Rank == 1).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        // [in, out] here and [out, in] in torch.
        void Linear(DenseLayer<double> layer, string name)
        {
            var kernel = layer.GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = of(name + ".weight", inputs * outputs, false);
            var turned = Enumerable.Range(0, inputs * outputs).Select(k => w[((k % outputs) * inputs) + (k / outputs)]);
            layer.SetParameters(new Vector<double>((layer.GetParameters().Length > w.Length ? turned.Concat(of(name + ".bias", outputs, true)) : turned).ToArray()));
        }

        void Conv(FRCRNConvLayer<double> layer, string conv, string norm = "")
        {
            string[] kinds = { "_re.weight", "_im.weight", "_re.bias", "_im.bias" };
            for (int k = 0; k < 4; k++) Set(layer.Weights[k], conv + kinds[k]);
            if (layer.Norm is not { } n) return;
            int channels = n.GetRunningMean().Length / 2;
            n.SetParameters(new Vector<double>(new[] { "weight", "bias", "running_mean", "running_var" }
                .SelectMany(p => of($"{norm}.bn_re.{p}", channels, true).Concat(of($"{norm}.bn_im.{p}", channels, true))).ToArray()));
        }

        void Memory(FRCRNMemoryLayer<double> layer, string name, int level)
        {
            string[] parts = { "re", "im" };
            for (int p = 0; p < 2; p++)
            {
                string at = $"{name}.fsmn_{parts[p]}_L{level}.";
                Linear(layer.Linears[2 * p], at + "linear");
                Linear(layer.Linears[(2 * p) + 1], at + "project");
                Set(layer.Memories[p], at + "conv1.weight");
            }
        }

        void Attention(FRCRNAttentionLayer<double> layer, string name)
        {
            string[] parts = { "fc_r.0", "fc_r.2", "fc_i.0", "fc_i.2" };
            for (int p = 0; p < 4; p++) Linear(layer.Linears[p], $"{name}.{parts[p]}");
        }

        int stages = network.Encoders.Count / 2;
        for (int u = 0; u < 2; u++)
        {
            string at = u == 0 ? "unet." : "unet2.";
            for (int i = 0; i < stages; i++)
            {
                Conv(network.Encoders[(u * stages) + i], $"{at}encoder{i}.conv.conv", $"{at}encoder{i}.bn");
                Conv(network.Decoders[(u * stages) + i], $"{at}decoder{i}.transconv.tconv", $"{at}decoder{i}.bn");
                if (i > 0) Memory(network.EncoderMemories[(u * (stages - 1)) + i - 1], $"{at}fsmn_enc{i}", 1);
                if (i + 1 < stages) Memory(network.DecoderMemories[(u * (stages - 1)) + i], $"{at}fsmn_dec{i}", 1);
                if (i + 1 < stages) Attention(network.Skips[(u * (stages - 1)) + i], $"{at}se_layer_enc{i}");
                if (i + 2 < stages) Attention(network.DecoderAttentions[(u * (stages - 2)) + i], $"{at}se_layer_dec{i}");
            }

            for (int level = 1; level <= 2; level++) Memory(network.Bottleneck[(2 * u) + level - 1], at + "fsmn", level);
            Conv(network.Outputs[u], at + "linear.conv");
        }
    }

    // Every tensor training must move, and what a torch state dict counts.
    private static double[][] Snapshot<T>(FRCRNNetworkLayer<T> network, Func<T, double> number)
        => network.Encoders.Concat(network.Decoders).Concat(network.Outputs)
            .SelectMany(c => c.Norm is null ? c.Weights.Select(w => w.ToArray()) : c.Weights.Select(w => w.ToArray()).Append(c.Norm.GetParameters().ToArray()))
            .Concat(network.EncoderMemories.Concat(network.DecoderMemories).Concat(network.Bottleneck)
                .SelectMany(m => m.Linears.Select(l => l.GetParameters().ToArray()).Concat(m.Memories.Select(w => w.ToArray()))))
            .Concat(network.Skips.Concat(network.DecoderAttentions).SelectMany(a => a.Linears.Select(l => l.GetParameters().ToArray())))
            .Select(t => t.Select(number).ToArray()).ToArray();

    [Fact]
    public void Spectrograms_MatchTheReference()
    {
        using var model = Create();
        model.Predict(Mixture(321));   // sizes the lazy layers
        Load(Network(model), SpectrumEnhancerReference.Weight);

        var output = model.Predict(Mixture(321));

        Assert.Equal(new[] { 2, 2, 321, 4 }, output.Shape.ToArray());
        var values = output.ToArray();
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(values[k * 521] - Expected[k], -1e-7, 1e-7);
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        var loss = new FRCRNLoss<double>(640, 320);
        Assert.Equal(15.994793869534503, loss.ComputeTapeLoss(Spectra(0), Spectra(1)).ToArray()[0], 6);
        var withNoisy = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorConcatenate(new[] { Spectra(0), Spectra(2) }, 1);
        Assert.Equal(3323.332850082033, loss.ComputeTapeLoss(withNoisy, Spectra(1)).ToArray()[0], 5);
    }

    [Fact]
    public void DefaultNetwork_HasTheReferenceSize()
    {
        var o = new FRCRNOptions();
        Assert.Equal((640, 320, 321, 128, 7, 128), (o.FFTSize, o.HopLength, o.NumFreqBins, o.EncoderChannels, o.NumStages, o.LstmHiddenSize));
        var network = new FRCRNNetworkLayer<float>(o.NumFreqBins, o.EncoderChannels, o.NumStages, o.LstmHiddenSize);
        network.SetTrainingMode(false);
        network.Forward(new Tensor<float>(new[] { 1, 2, 321, 1 }));

        // The released weights, each counted once, without the layers that code creates and never runs.
        Assert.Equal(12837596, Snapshot(network, v => (double)v).Sum(t => (long)t.Length));
    }

    [Fact]
    public void Training_UpdatesEveryTensor()
    {
        // The attention has an eighth of the channels as hidden units, and a single one can start out dead.
        using var model = Create(("FFTSize", 64), ("HopLength", 32), ("NumStages", 3), ("EncoderChannels", 64), ("Seed", 3));
        var input = Mixture(33);
        model.Predict(input);
        var before = Snapshot(Network(model), v => v);

        for (int i = 0; i < 3; i++) model.Train(input, Mixture(33));

        var after = Snapshot(Network(model), v => v);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Enhanced(params (string Option, object Value)[] changes)
        {
            using var model = Create(new[] { ("FFTSize", (object)64), ("HopLength", 32), ("NumStages", 3), ("Seed", 5) }.Concat(changes).ToArray());
            model.Predict(Mixture(33));
            var clean = model.Enhance(BandSplitRNNReference.Recording(405));
            Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
            return clean.ToArray();
        }

        var expected = Enhanced();
        Assert.Equal(expected, Enhanced());
        Assert.NotEqual(expected, Enhanced(("HopLength", 16)));
    }

    [Fact]
    public void StrengthAndNoiseProfile_ChangeTheResult()
    {
        using var model = Create(("FFTSize", 64), ("HopLength", 32), ("NumStages", 3));
        SpectrumEnhancerSizes.AssertStrengthAndProfile(model);
    }

    [Fact]
    public void TooFewFrequencies_AreRefused()
        => Assert.Throws<ArgumentException>(() => Create(("FFTSize", 512)));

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
}
