using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The band-split RoFormers (Lu et al. 2023, Wang et al. 2023) against the reference implementation their released weights
/// come from, <c>ZFTurbo/Music-Source-Separation-Training</c>.
/// </summary>
public abstract class BandRoFormerPaperTests
{
    // torch 2.16 (float64): the reference models with dim 8, depth 2, two heads of 6, a 64-point FFT, hop 16 and two sources,
    // every parameter set to Weight(its name), on Recording(300): every 133rd value of [2, 2, samples].
    protected abstract double[] ExpectedAudio { get; }

    protected abstract int ExpectedSamples { get; }

    /// <summary>The reference's module names for the norm behind a block, or behind the last one.</summary>
    protected abstract string NormName(int index);

    /// <summary>A small model with some options set.</summary>
    protected abstract AudioNeuralNetworkBase<double> Create(params (string Option, object Value)[] changes);

    protected static TOptions Changed<TOptions>(TOptions options, (string Option, object Value)[] changes) where TOptions : class
    {
        foreach (var (option, value) in changes) typeof(TOptions).GetProperty(option)!.SetValue(options, value);
        return options;
    }

    protected static NeuralNetworkArchitecture<T> Architecture<T>(int bins) => new(inputFeatures: bins, outputSize: bins);

    private static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        bool gain = name.EndsWith("gamma", StringComparison.Ordinal);
        return Enumerable.Range(0, count).Select(k => (gain ? 1.0 : 0.0) + ((gain ? 0.2 : 0.12)
            * Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97))))).ToArray();
    }

    private static Tensor<double> Mixture(int batch = 2, int frames = 8)
    {
        var x = new Tensor<double>(new[] { batch, 4, 33, frames });
        for (int b = 0; b < batch; b++)
            for (int c = 0; c < 4; c++)
                for (int k = 0; k < 33; k++)
                    for (int t = 0; t < frames; t++)
                        x[b, c, k, t] = Math.Sin((0.3 * t * (b + 1)) + (0.7 * c) + (0.21 * k)) + (0.2 * Math.Cos((1.3 * t * (c + 1)) - (0.4 * k)));
        return x;
    }

    private static Tensor<double> Recording(int samples)
    {
        var x = new Tensor<double>(new[] { 2, samples });
        for (int t = 0; t < samples; t++)
        {
            x[0, t] = (0.4 * Math.Sin(0.05 * t)) + (0.2 * Math.Sin((0.7 * t) + 1) * Math.Sin(0.002 * t));
            x[1, t] = (0.3 * Math.Sin((0.05 * t) + 0.5)) + (0.25 * Math.Sin(1.9 * t) * Math.Cos(0.003 * t));
        }

        return x;
    }

    private static BandRoFormerNetworkLayer<double> Network(AudioNeuralNetworkBase<double> model)
        => Assert.IsType<BandRoFormerNetworkLayer<double>>(Assert.Single(model.Layers));

    private static IEnumerable<LayerBase<double>> Weighted(AudioNeuralNetworkBase<double> model)
        => Network(model).WeightedLayers().SelectMany(l => l is RoFormerBlockLayer<double> block ? block.WeightedLayers() : new[] { l });

    /// <summary>Sets every weight of a model that has already run once, by the reference's parameter names.</summary>
    internal static void Load(AudioNeuralNetworkBase<double> model, Func<int, string> normName, Func<string, int, double[]> weight)
    {
        var network = Network(model);
        void Norm(LayerBase<double> layer, string name)
            => layer.SetParameters(new Vector<double>(weight(name + ".gamma", layer.GetParameters().Length)));
        // [in, out] here and [out, in] in torch.
        void Linear(DenseLayer<double> layer, string name, bool bias = true)
        {
            var kernel = layer.GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = weight(name + ".weight", inputs * outputs);
            layer.SetParameters(new Vector<double>(Enumerable.Range(0, inputs * outputs)
                .Select(k => w[((k % outputs) * inputs) + (k / outputs)]).Concat(bias ? weight(name + ".bias", outputs) : Array.Empty<double>()).ToArray()));
        }

        int bands = network.Split.Count;
        for (int b = 0; b < bands; b++)
        {
            Norm(network.SplitNorms[b], $"band_split.to_features.{b}.0");
            Linear(network.Split[b], $"band_split.to_features.{b}.1");
        }

        for (int i = 0; i < network.Blocks.Count; i++)
        {
            string name = $"layers.{i / 2}.{i % 2}.layers.0";
            var layers = network.Blocks[i].WeightedLayers().ToArray();
            Norm(layers[0], name + ".0.norm");
            Linear((DenseLayer<double>)layers[1], name + ".0.to_qkv", bias: false);
            Linear((DenseLayer<double>)layers[2], name + ".0.to_gates");
            Linear((DenseLayer<double>)layers[3], name + ".0.to_out.0", bias: false);
            Norm(layers[4], name + ".1.net.0");
            Linear((DenseLayer<double>)layers[5], name + ".1.net.1");
            Linear((DenseLayer<double>)layers[6], name + ".1.net.4");
        }

        for (int i = 0; i < network.Norms.Count; i++) Norm(network.Norms[i], normName(i));
        int perMask = network.LayersPerMask;
        for (int i = 0; i < network.Masks.Count; i++)
            Linear(network.Masks[i], $"mask_estimators.{i / (bands * perMask)}.to_freqs.{i / perMask % bands}.0.{2 * (i % perMask)}");
    }

    private AudioNeuralNetworkBase<double> Loaded(params (string Option, object Value)[] changes)
    {
        var model = Create(changes);
        // Sizes the lazy layers.
        ((IMusicSourceSeparator<double>)model).Separate(Recording(40));
        Load(model, NormName, Weight);
        return model;
    }

    private static double[] Separated(AudioNeuralNetworkBase<double> model, Tensor<double> audio)
    {
        var result = ((IMusicSourceSeparator<double>)model).Separate(audio);
        return result.GetSource("a").ToArray().Concat(result.GetSource("b").ToArray()).ToArray();
    }

    [Fact]
    public void Separation_MatchesTheReference()
    {
        using var model = Loaded();

        var values = Separated(model, Recording(300));

        Assert.Equal(1200, values.Length);
        for (int k = 0; k < ExpectedAudio.Length; k++)
        {
            int at = k * 133;
            Assert.Equal(ExpectedAudio[k], values[(at / ExpectedSamples * 300) + (at % ExpectedSamples)], 9);
        }
    }

    [Fact]
    public void Output_ScalesWithTheMixture()
    {
        // Every band and every block is normalized, so a louder mixture gets the same masks.
        using var model = Loaded();
        var quiet = model.Predict(Mixture()).ToArray();
        var loud = Mixture();
        for (int i = 0; i < loud.Length; i++) loud[i / 1056, i / 264 % 4, i / 8 % 33, i % 8] *= 3;

        var output = model.Predict(loud);

        Assert.Equal(new[] { 2, 8, 33, 8 }, output.Shape.ToArray());
        var values = output.ToArray();
        for (int i = 0; i < quiet.Length; i += 31) Assert.Equal(3 * quiet[i], values[i], 9);
    }

    // Single precision: these are the full-size models.
    protected static void AssertSize(AudioNeuralNetworkBase<float> model, double millions)
    {
        using (model)
        {
            model.Predict(new Tensor<float>(new[] { 1, 4, 1025, 1 }));
            var network = Assert.IsType<BandRoFormerNetworkLayer<float>>(Assert.Single(model.Layers));
            long count = network.WeightedLayers().SelectMany(l => l is RoFormerBlockLayer<float> block ? block.WeightedLayers() : new[] { l })
                .SelectMany(l => l.GetTrainableParameters()).Sum(p => (long)p.Length);
            Assert.InRange(count / 1e6, millions - 0.1, millions + 0.1);
        }
    }

    [Fact]
    public void Training_UpdatesEveryLayer()
    {
        using var model = Create(("LearningRate", 1e-2));
        var input = Mixture();
        model.Predict(input);
        var target = new Tensor<double>(new[] { 2, 8, 33, 8 });
        for (int i = 0; i < target.Length; i++) target[i / 2112, i / 264 % 8, i / 8 % 33, i % 8] = 0.5 * Math.Sin(0.37 * i);
        double[][] Snapshot() => Weighted(model).Select(l => l.GetParameters().ToArray()).ToArray();
        var before = Snapshot();

        for (int i = 0; i < 3; i++) model.Train(input, target);

        var after = Snapshot();
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"weighted layer {l} did not train");
    }

    private double[] Trained(params (string Option, object Value)[] changes)
    {
        using var model = Loaded(changes.Append(("DropoutRate", (object)0.0)).ToArray());
        for (int i = 0; i < 3; i++) model.Train(Mixture(), new Tensor<double>(new[] { 2, 8, 33, 8 }));
        return Weighted(model).SelectMany(l => l.GetParameters().ToArray()).ToArray();
    }

    [Fact]
    public void WeightDecay_ChangesTraining()
    {
        Assert.NotEqual(Trained(("WeightDecay", 0.0)), Trained(("WeightDecay", 0.5)));
        Assert.Equal(Trained(("WeightDecay", 0.5)), Trained(("WeightDecay", 0.5)));
    }

    [Fact]
    public void LossOptions_ChangeTheLoss()
    {
        var expected = Trained();
        Assert.NotEqual(expected, Trained(("LossWindowSizes", new[] { 64 })));
        Assert.NotEqual(expected, Trained(("LossHopLength", 9)));
    }

    [Fact]
    public void AudioOptions_ChangeTheSeparation()
    {
        var recording = Recording(400);
        double[] Pieces(params (string Option, object Value)[] changes)
        {
            using var model = Loaded(new[] { ("SampleRate", (object)100), ("SegmentSeconds", 2.0) }.Concat(changes).ToArray());
            return Separated(model, recording);
        }

        var expected = Pieces();
        Assert.NotEqual(expected, Pieces(("SampleRate", 150)));
        Assert.NotEqual(expected, Pieces(("HopLength", 8)));
        Assert.NotEqual(expected, Pieces(("SegmentSeconds", 3.0)));
        Assert.NotEqual(expected, Pieces(("SegmentOverlap", 0.25)));
    }

    [Fact]
    public void MonoRecordings_AreCopiedToBothChannels()
    {
        using var model = Loaded();
        var separator = (IMusicSourceSeparator<double>)model;
        var stereo = new Tensor<double>(new[] { 2, 300 });
        var mono = new Tensor<double>(new[] { 300 });
        for (int t = 0; t < 300; t++) mono[t] = stereo[0, t] = stereo[1, t] = Recording(300)[0, t];

        var expected = separator.Separate(stereo).GetSource("a");
        var result = separator.Separate(mono);

        Assert.Equal(new[] { 300 }, result.GetSource("a").Shape.ToArray());
        for (int t = 0; t < 300; t += 17) Assert.Equal((expected[0, t] + expected[1, t]) / 2, result.GetSource("a")[t], 9);
        var mask = separator.GetSourceMask(mono, "b");
        Assert.Equal(33, mask.Shape[1]);
        Assert.All(mask.ToArray(), v => Assert.InRange(v, 0.0, 1.0));
    }
}

/// <summary>BS-RoFormer's sizes and values.</summary>
public class BSRoFormerPaperTests : BandRoFormerPaperTests
{
    protected override double[] ExpectedAudio => new[]
    {
        0.010443891765307892, 0.02278348687709673, 0.024955183183657553,
        -0.0013853384803484382, -0.009243054568705068, 0.012462152287221471,
        0.01566202502719914, 0.0014595289076931794, -0.010765839719326615,
        0.002746336219024966,
    };

    protected override int ExpectedSamples => 300;

    protected override string NormName(int index) => "final_norm";

    protected override AudioNeuralNetworkBase<double> Create(params (string Option, object Value)[] changes)
    {
        var options = Changed(Small(), changes);
        return new BSRoFormer<double>(Architecture<double>(options.NumFreqBins), options);
    }

    private static BSRoFormerOptions Small() => new()
    {
        FftSize = 64, HopLength = 16, BandWidths = new[] { 2, 3, 4, 8, 16 }, TransformerDim = 8, NumTransformerLayers = 2, NumAttentionHeads = 2,
        HeadDim = 6, MaskHiddenDim = 16, NumStems = 2, Sources = new[] { "a", "b" }, LossWindowSizes = new[] { 128, 64, 32 }, LossHopLength = 7,
    };

    [Theory]
    [InlineData(12, 93.4)]   // Lu et al. 2023, Sec. 3.2
    [InlineData(9, 82.8)]    // Wang et al. 2023, Table 1
    [InlineData(6, 72.2)]
    public void Size_IsThePublishedOne(int depth, double millions)
    {
        AssertSize(new BSRoFormer<float>(Architecture<float>(1025), new BSRoFormerOptions { NumTransformerLayers = depth, NumStems = 1 }), millions);
    }

    [Fact]
    public void Bands_FollowTheTransformLength()
    {
        Assert.Equal(62, new BSRoFormerOptions().BandWidths.Length);
        foreach (int size in new[] { 64, 512, 2048, 4096 })
            Assert.Equal((size / 2) + 1, new BSRoFormerOptions { FftSize = size }.BandWidths.Sum());
        Assert.Throws<ArgumentException>(() => Create(("BandWidths", new[] { 2, 3 })));

        // The transform is as long as the next power of two.
        Assert.Equal(1025, new BSRoFormerOptions { FftSize = 1500 }.NumFreqBins);
        Assert.Equal(1025, new MelBandRoFormerOptions { FftSize = 1500 }.NumFreqBins);
        Assert.Equal(1025, new BandSplitRNNOptions { FftSize = 1500 }.NumFreqBins);
    }

    [Fact]
    public void DefaultMelLayers_HaveThePublishedBands()
    {
        var (starts, widths) = MelBandRoFormerOptions.Bands(44100, 60, 1025);
        var network = Assert.IsType<BandRoFormerNetworkLayer<float>>(Assert.Single(
            AiDotNet.Helpers.LayerHelper<float>.CreateDefaultMelBandRoFormerLayers(numTransformerLayers: 1)));
        var metadata = network.GetMetadata();
        Assert.Contains(string.Join(",", starts), metadata.Values);
        Assert.Contains(string.Join(",", widths), metadata.Values);
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        // torch: the mean absolute error of the inverse transforms of Spectra(0) and Spectra(1), plus that of their complex
        // spectrograms with windows of 128, 64 and 32.
        static Tensor<double> Spectra(int s)
        {
            var x = new Tensor<double>(new[] { 2, 8, 33, 6 });
            for (int i = 0; i < x.Length; i++) x[i / 1584, i / 198 % 8, i / 6 % 33, i % 6] = Math.Sin((0.31 * i * (s + 1)) + (0.017 * i * i));
            return x;
        }

        var loss = new BandRoFormerLoss<double>(64, 16, new[] { 128, 64, 32 }, 7);
        Assert.Equal(1.919388479708321, loss.ComputeTapeLoss(Spectra(0), Spectra(1)).ToArray()[0], 9);
        // Vectors have no frames to rebuild a recording from: the mean absolute error of the values.
        Assert.Equal(Spectra(0).ToArray().Zip(Spectra(1).ToArray(), (a, b) => Math.Abs(a - b)).Average(),
            loss.CalculateLoss(new Vector<double>(Spectra(0).ToArray()), new Vector<double>(Spectra(1).ToArray())), 9);
    }
}

/// <summary>Mel-Band RoFormer's sizes and values.</summary>
public class MelBandRoFormerPaperTests : BandRoFormerPaperTests
{
    protected override double[] ExpectedAudio => new[]
    {
        -0.00246597797670943, -0.002377683847752035, -0.005093470450266589,
        0.0015726494881049596, 0.002962864520753055, 0.005245465294068957,
        0.002083395118709183, 0.00972473103137785, 0.0019404156026534942,
    };

    // The reference drops the samples after its last whole hop.
    protected override int ExpectedSamples => 288;

    protected override string NormName(int index) => $"layers.{index / 2}.{index % 2}.norm";

    protected override AudioNeuralNetworkBase<double> Create(params (string Option, object Value)[] changes)
    {
        var options = Changed(Small(), changes);
        return new MelBandRoFormer<double>(Architecture<double>(options.NumFreqBins), options);
    }

    private static MelBandRoFormerOptions Small() => new()
    {
        FftSize = 64, HopLength = 16, NumMelBands = 8, TransformerDim = 8, NumTransformerLayers = 2, NumAttentionHeads = 2, HeadDim = 6,
        MaskHiddenDim = 16, NumMaskHiddenLayers = 2, NumStems = 2, Sources = new[] { "a", "b" }, LossWindowSizes = new[] { 128, 64, 32 }, LossHopLength = 7,
    };

    [Theory]
    [InlineData(9, 94.8)]   // Wang et al. 2023, Table 1
    [InlineData(6, 84.2)]
    public void Size_IsThePublishedOne(int depth, double millions)
    {
        AssertSize(new MelBandRoFormer<float>(Architecture<float>(1025), new MelBandRoFormerOptions { NumTransformerLayers = depth, NumStems = 1 }), millions);
    }
}
