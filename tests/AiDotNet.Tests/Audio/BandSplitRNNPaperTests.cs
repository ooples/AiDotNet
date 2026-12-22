using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Audio.Enhancement;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Weights and signals shared by the band-split RNN tests (Luo and Yu 2023, Yu et al. 2023). The authors released no weights;
/// the expected values come from the public implementation in ESPnet, <c>espnet2/enh/layers/bsrnn.py</c>.
/// </summary>
internal static class BandSplitRNNReference
{
    internal static TOptions Changed<TOptions>(TOptions options, (string Option, object Value)[] changes) where TOptions : class
    {
        foreach (var (option, value) in changes) typeof(TOptions).GetProperty(option)!.SetValue(options, value);
        return options;
    }

    internal static double[] Weight(string name, int count, bool gain)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, count).Select(k => (gain ? 1.0 : 0.0) + ((gain ? 0.2 : 0.12)
            * Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97))))).ToArray();
    }

    internal static Tensor<double> Mixture(int channels)
    {
        var x = new Tensor<double>(new[] { 2, channels, 33, 8 });
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < channels; c++)
                for (int k = 0; k < 33; k++)
                    for (int t = 0; t < 8; t++)
                        x[b, c, k, t] = Math.Sin((0.3 * t * (b + 1)) + (0.7 * c) + (0.21 * k)) + (0.2 * Math.Cos((1.3 * t * (c + 1)) - (0.4 * k)));
        return x;
    }

    internal static Tensor<double> Spectra(int s, int channels)
    {
        var x = new Tensor<double>(new[] { 2, channels, 33, 6 });
        for (int i = 0; i < x.Length; i++)
            x[i / (channels * 198), i / 198 % channels, i / 6 % 33, i % 6] = Math.Sin((0.31 * i * (s + 1)) + (0.017 * i * i));
        return x;
    }

    internal static Tensor<double> Recording(int samples)
    {
        var x = new Tensor<double>(new[] { samples });
        for (int t = 0; t < samples; t++) x[t] = (0.4 * Math.Sin(0.05 * t)) + (0.2 * Math.Sin((0.7 * t) + 1) * Math.Cos(0.01 * t));
        return x;
    }

    internal static BandSplitRNNNetworkLayer<double>[] Networks(AudioNeuralNetworkBase<double> model)
        => model.Layers.Select(l => Assert.IsType<BandSplitRNNNetworkLayer<double>>(l)).ToArray();

    /// <summary>Every layer that holds weights, down to the norms, LSTMs and dense layers.</summary>
    internal static IEnumerable<LayerBase<T>> Weighted<T>(BandSplitRNNNetworkLayer<T> network)
        => network.WeightedLayers().SelectMany(l => l is SCNetDualPathLayer<T> pair
            ? new LayerBase<T>[]
            {
                pair.TimePath.Norm, pair.TimePath.Lstm.Ahead, pair.TimePath.Lstm.Behind, pair.TimePath.Out,
                pair.FrequencyPath.Norm, pair.FrequencyPath.Lstm.Ahead, pair.FrequencyPath.Lstm.Behind, pair.FrequencyPath.Out,
            }
            : new[] { l });

    /// <summary>Sets every weight of a model that has already run once, by the reference's parameter names.</summary>
    internal static void Load(AudioNeuralNetworkBase<double> model)
    {
        var networks = Networks(model);
        for (int s = 0; s < networks.Length; s++) Load(networks[s], $"s{s}.");
    }

    private static void Load(BandSplitRNNNetworkLayer<double> network, string prefix)
    {
        double[] Of(string name, int count, bool gain = false) => Weight(prefix + name, count, gain);
        void Norm(LayerBase<double> layer, string name)
        {
            int channels = layer.GetParameters().Length / 2;
            layer.SetParameters(new Vector<double>(Of(name + ".weight", channels, gain: true).Concat(Of(name + ".bias", channels)).ToArray()));
        }

        // [in, out] here and [out, in] in torch.
        void Linear(DenseLayer<double> layer, string name)
        {
            var kernel = layer.GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = Of(name + ".weight", inputs * outputs);
            layer.SetParameters(new Vector<double>(Enumerable.Range(0, inputs * outputs)
                .Select(k => w[((k % outputs) * inputs) + (k / outputs)]).Concat(Of(name + ".bias", outputs)).ToArray()));
        }

        // Torch stacks the input, forget, cell and output gates and has two biases that it adds; LSTMLayer orders them
        // forget, input, cell, output and has one.
        void Lstm(LSTMLayer<double> layer, string name, string direction, int input, int units)
        {
            double[] Gates(string kind, int width)
            {
                var values = Of($"{name}.{kind}_l0{direction}", 4 * units * width);
                return new[] { 1, 0, 2, 3 }.SelectMany(g => values.Skip(g * units * width).Take(units * width)).ToArray();
            }

            layer.SetParameters(new Vector<double>(Gates("weight_ih", input).Concat(Gates("weight_hh", units))
                .Concat(Gates("bias_ih", 1).Zip(Gates("bias_hh", 1), (a, b) => a + b)).ToArray()));
        }

        int bands = network.Split.Count;
        for (int b = 0; b < bands; b++)
        {
            Norm(network.SplitNorms[b], $"band_split.norm.{b}");
            Linear(network.Split[b], $"band_split.fc.{b}");
        }

        for (int i = 0; i < network.Blocks.Count; i++)
            foreach (var (path, axis) in new[] { (network.Blocks[i].TimePath, "time"), (network.Blocks[i].FrequencyPath, "freq") })
            {
                var kernel = path.Out.GetTrainableParameters()[0];
                int units = kernel.Shape[0] / 2, channels = kernel.Shape[1];
                Norm(path.Norm, $"norm_{axis}.{i}");
                Lstm(path.Lstm.Ahead, $"rnn_{axis}.{i}", "", channels, units);
                Lstm(path.Lstm.Behind, $"rnn_{axis}.{i}", "_reverse", channels, units);
                Linear(path.Out, $"fc_{axis}.{i}");
            }

        for (int i = 0; i < network.OutputNorms.Count; i++)
        {
            string name = $"mask_decoder.mlp_{(i < bands ? "mask" : "residual")}.{i % bands}";
            Norm(network.OutputNorms[i], name + ".0");
            Linear(network.Outputs[2 * i], name + ".1");
            Linear(network.Outputs[(2 * i) + 1], name + ".3");
        }
    }

    internal static void AssertEveryLayerTrains(AudioNeuralNetworkBase<double> model, Tensor<double> input, int outputChannels)
    {
        var target = new Tensor<double>(new[] { 2, outputChannels, 33, 8 });
        for (int i = 0; i < target.Length; i++) target[i / (outputChannels * 264), i / 264 % outputChannels, i / 8 % 33, i % 8] = 0.5 * Math.Sin(0.37 * i);
        double[][] Snapshot() => Networks(model).SelectMany(Weighted).Select(l => l.GetParameters().ToArray()).ToArray();
        var before = Snapshot();

        for (int i = 0; i < 3; i++) model.Train(input, target);

        var after = Snapshot();
        Assert.All(after, layer => Assert.All(layer, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"weighted layer {l} did not train");
    }

    // Single precision: these are the full-size networks.
    internal static long Size(BandSplitRNNNetworkLayer<float> network, int inputChannels)
    {
        network.Forward(new Tensor<float>(new[] { 1, inputChannels, network.Bins, 1 }));
        return Weighted(network).Sum(l => (long)l.GetParameters().Length);
    }
}

/// <summary>Band-split RNN music separation.</summary>
public class BandSplitRNNPaperTests
{
    // torch (float64): two stereo networks over bands of 2, 3, 4, 8 and 16 bins, every parameter set to Weight(its name), on
    // Mixture(4): every 457th value of [2, 8, 33, 8].
    private static readonly double[] Expected =
    {
        -0.027594737708568573, 0.026534758508205414, -0.10559369623661041, 0.010546053759753704, 0.0031203769613057375,
        0.06729735434055328, 0.04536639526486397, 0.06815481185913086, 0.022808510810136795, 0.028466129675507545,
    };

    private static BandSplitRNN<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new BandSplitRNNOptions
        {
            FftSize = 64, HopLength = 16, BandWidths = new[] { 2, 3, 4, 8, 16 }, FusionDim = 8, NumBandRnnLayers = 2, BandRnnHiddenSize = 5,
            SequenceRnnHiddenSize = 6, MaskHiddenDim = 12, NumStems = 2, Sources = new[] { "a", "b" },
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
    }

    private static BandSplitRNN<double> Loaded(params (string Option, object Value)[] changes)
    {
        var model = Create(changes);
        model.Predict(BandSplitRNNReference.Mixture(4));   // sizes the lazy layers
        BandSplitRNNReference.Load(model);
        return model;
    }

    [Fact]
    public void Spectrograms_MatchTheReference()
    {
        using var model = Loaded();

        var output = model.Predict(BandSplitRNNReference.Mixture(4));

        Assert.Equal(new[] { 2, 8, 33, 8 }, output.Shape.ToArray());
        var values = output.ToArray();
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(values[k * 457] - Expected[k], -1e-7, 1e-7);
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        // torch: the mean absolute errors of the real parts, the imaginary parts and the inverse transforms.
        var loss = new BandRoFormerLoss<double>(64, 16, Array.Empty<int>(), 1, parts: true);
        Assert.Equal(1.7190097830925024, loss.ComputeTapeLoss(BandSplitRNNReference.Spectra(0, 8), BandSplitRNNReference.Spectra(1, 8)).ToArray()[0], 9);
    }

    [Fact]
    public void DefaultBands_ArePublishedOnes()
    {
        var options = new BandSplitRNNOptions();

        // The public crlandsc/Music-Demixing-with-Band-Split-RNN gives these widths for the paper's V7.
        Assert.Equal(new[]
        {
            5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 12, 11, 12, 11, 12, 12, 11, 12, 11, 12, 12, 11, 23, 24, 23, 23, 23, 24, 23, 23,
            46, 47, 46, 47, 46, 47, 46, 47, 92, 93, 96,
        }, options.BandWidthsFor("vocals"));
        Assert.Equal(options.BandWidthsFor("vocals"), options.BandWidthsFor("other"));
        Assert.Equal(30, options.BandWidthsFor("bass").Length);
        Assert.Equal(55, options.BandWidthsFor("drums").Length);
        Assert.All(options.Sources, s => Assert.Equal(1025, options.BandWidthsFor(s).Sum()));
        Assert.Equal(new[] { 5 }, new BandSplitRNNOptions { BandWidths = new[] { 5 } }.BandWidthsFor("bass"));
        Assert.Throws<ArgumentException>(() => Create(("BandWidths", new[] { 2, 3 })));
    }

    [Theory]
    [InlineData("vocals", 28018064)]
    [InlineData("bass", 27287312)]
    [InlineData("drums", 28948112)]
    public void DefaultNetworks_HaveTheReferenceSize(string source, long expected)
    {
        var o = new BandSplitRNNOptions();
        int bands = o.BandWidthsFor(source).Length;
        var network = new BandSplitRNNNetworkLayer<float>(4, o.BandWidthsFor(source), o.FusionDim, o.NumBandRnnLayers, o.BandRnnHiddenSize,
            o.SequenceRnnHiddenSize, o.MaskHiddenDim, residual: false);

        // Torch's LSTMs have a second bias per gate, which it adds to the first.
        long secondBiases = 2L * o.NumBandRnnLayers * 2 * 4 * 256;
        Assert.True(bands > 0);
        Assert.Equal(expected - secondBiases, BandSplitRNNReference.Size(network, 4));
    }

    [Fact]
    public void Training_UpdatesEveryLayer()
    {
        using var model = Loaded();
        BandSplitRNNReference.AssertEveryLayerTrains(model, BandSplitRNNReference.Mixture(4), 8);
    }

    [Fact]
    public void AudioOptions_ChangeTheSeparation()
    {
        double[] Pieces(params (string Option, object Value)[] changes)
        {
            using var model = Loaded(new[] { ("SampleRate", (object)100), ("SegmentSeconds", 2.0), ("SegmentOverlap", 0.5) }.Concat(changes).ToArray());
            var result = model.Separate(BandSplitRNNReference.Recording(400));
            Assert.Equal(new[] { 400 }, result.GetSource("a").Shape.ToArray());
            return result.GetSource("a").ToArray();
        }

        var expected = Pieces();
        Assert.NotEqual(expected, Pieces(("HopLength", 8)));
        Assert.NotEqual(expected, Pieces(("SegmentSeconds", 3.0)));
        Assert.NotEqual(expected, Pieces(("SegmentOverlap", 0.25)));
    }

    [Fact]
    public void Clone_KeepsSizesThatFollowOtherOptions()
    {
        var copy = new BandSplitRNNOptions(new BandSplitRNNOptions { Seed = 3 }) { FusionDim = 32, FftSize = 512 };
        Assert.Equal((3, 128, 257), (copy.Seed, copy.MaskHiddenDim, copy.NumFreqBins));
    }
}

/// <summary>Band-split RNN speech enhancement.</summary>
public class BandSplitRNNEnhancerPaperTests
{
    // As above with one mono network that also adds a spectrogram, on Mixture(2): every 101st value of [2, 2, 33, 8].
    private static readonly double[] Expected =
    {
        0.09225870668888092, 0.05264662578701973, -0.012882973067462444, 0.0438934750854969, 0.14967091381549835, -0.012528490275144577,
        0.0034121498465538025, 0.005062285810709, -0.002635020762681961, 0.0492011159658432, 0.0501241609454155,
    };

    private static BandSplitRNNEnhancer<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new BandSplitRNNEnhancerOptions
        {
            FFTSize = 64, HopLength = 16, BandWidths = new[] { 2, 3, 4, 8, 16 }, FusionDim = 8, NumRnnLayers = 2, BandRnnHiddenSize = 5, MaskHiddenDim = 12,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
    }

    private static BandSplitRNNEnhancer<double> Loaded(params (string Option, object Value)[] changes)
    {
        var model = Create(changes);
        model.Predict(BandSplitRNNReference.Mixture(2));   // sizes the lazy layers
        BandSplitRNNReference.Load(model);
        return model;
    }

    [Fact]
    public void Spectrograms_MatchTheReference()
    {
        using var model = Loaded();

        var values = model.Predict(BandSplitRNNReference.Mixture(2)).ToArray();

        Assert.Equal(1056, values.Length);
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(values[k * 101] - Expected[k], -1e-7, 1e-7);
    }

    [Fact]
    public void Loss_MatchesThePapersEquation()
    {
        // torch at 2 kHz: windows of 20, 40, 60 and 80 samples.
        var loss = new BandSplitRNNEnhancerLoss<double>(64, 16, 64, 2000);
        Assert.Equal(0.6958524039415896, loss.ComputeTapeLoss(BandSplitRNNReference.Spectra(0, 2), BandSplitRNNReference.Spectra(1, 2)).ToArray()[0], 9);
    }

    [Fact]
    public void DefaultNetwork_HasTheReferenceSize()
    {
        var o = new BandSplitRNNEnhancerOptions();
        Assert.Equal(new[] { 7, 6, 7, 6, 6, 7, 6, 7, 6, 6, 7, 6, 7, 6, 6, 7, 6, 7, 6, 6, 16, 16, 16, 16, 16, 16, 33 }, o.ResolvedBandWidths);
        Assert.Equal(34, new BandSplitRNNEnhancerOptions { SampleRate = 48000, FFTSize = 960 }.ResolvedBandWidths.Length);
        var network = new BandSplitRNNNetworkLayer<float>(2, o.ResolvedBandWidths, o.FusionDim, o.NumRnnLayers, o.BandRnnHiddenSize,
            o.BandRnnHiddenSize, o.MaskHiddenDim, residual: true);

        // Torch's LSTMs have a second bias per gate, which it adds to the first.
        Assert.Equal(10080140 - (2 * 6 * 2 * 4 * 192), BandSplitRNNReference.Size(network, 2));
    }

    [Fact]
    public void Training_UpdatesEveryLayer()
    {
        using var model = Loaded();
        BandSplitRNNReference.AssertEveryLayerTrains(model, BandSplitRNNReference.Mixture(2), 2);
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Pieces(params (string Option, object Value)[] changes)
        {
            using var model = Loaded(new[] { ("SampleRate", (object)200), ("SegmentSeconds", 1.0) }.Concat(changes).ToArray());
            var clean = model.Enhance(BandSplitRNNReference.Recording(400));
            Assert.Equal(new[] { 400 }, clean.Shape.ToArray());
            return clean.ToArray();
        }

        var expected = Pieces();
        Assert.NotEqual(expected, Pieces(("HopLength", 8)));
        Assert.NotEqual(expected, Pieces(("SegmentSeconds", 1.5)));
        Assert.NotEqual(expected, Pieces(("SegmentOverlap", 0.25)));
    }

    [Fact]
    public void StrengthAndNoiseProfile_ChangeTheResult()
    {
        using var model = Loaded();
        var noisy = BandSplitRNNReference.Recording(400);
        var clean = model.Enhance(noisy).ToArray();

        model.EnhancementStrength = 0.25;
        var blended = model.Enhance(noisy).ToArray();
        for (int t = 0; t < 400; t += 7) Assert.Equal((0.25 * clean[t]) + (0.75 * noisy[t]), blended[t], 9);

        model.EnhancementStrength = 0;
        for (int t = 0; t < 400; t += 7) Assert.Equal(noisy[t], model.Enhance(noisy)[t], 9);

        model.EnhancementStrength = 1;
        model.EstimateNoiseProfile(new Tensor<double>(new[] { 400 }));
        var silent = model.Enhance(noisy).ToArray();
        for (int t = 0; t < 400; t += 7) Assert.Equal(clean[t], silent[t], 6);
        Assert.NotEqual(clean, model.EnhanceWithReference(noisy, noisy).ToArray());
    }
}
