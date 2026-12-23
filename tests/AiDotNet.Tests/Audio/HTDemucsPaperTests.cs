using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Hybrid Transformer Demucs (Rouard et al. 2023). The expected values come from the authors' htdemucs.py in torch (float64), with
/// every parameter set to a formula of its name.
/// </summary>
public class HTDemucsPaperTests
{
    // Every 401st value of [2, 2, 1001]: mono, a transformer as wide as the last level.
    private static readonly double[] Mono =
    {
        0.11298158028929711, 0.13871619485911219, 0.03746620208959027, 0.2745922369641277, 0.2620924960808234, -0.06803114840892016,
        0.19051127721174593, 0.11315223780900027, 0.1705077476802258, 0.2531595757242475,
    };

    // Every 802nd of [2, 4, 1001]: stereo, a wider transformer.
    private static readonly double[] Stereo =
    {
        -0.009645163928893363, 0.5060065470791475, 0.07069233774857375, 0.3538825575656999, 0.32534329289384356, 0.5084551727038548,
        -0.07143306403427759, -0.07179501167760141, 0.1708287184423977, 0.21201667624889198,
    };

    private static readonly HashSet<string> LayerNorms = ["norm1", "norm2", "norm3", "norm_out", "norm_in", "norm_in_t"];

    private static HTDemucsOptions Small() => new()
    {
        FftSize = 256, NumChannels = 1, EncoderChannels = [4, 8], NumTransformerLayers = 3, TransformerDim = 8, NumAttentionHeads = 2,
        ResidualCompression = 2, DecoderResidualBranches = true, NumStems = 2, Sources = ["a", "b"], SampleRate = 1000,
    };

    private static HTDemucs<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(Small(), changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 0), options);
    }

    private static HTDemucsNetworkLayer<double> Network(HTDemucs<double> model) => Assert.IsType<HTDemucsNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Mixture(int channels, int samples = 1001)
    {
        var x = new Tensor<double>(new[] { 2, channels, samples });
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < channels; c++)
                for (int t = 0; t < samples; t++) x[b, c, t] = Math.Sin((0.05 * t * (b + 1)) + c) + (0.3 * Math.Cos((0.41 * t) - (0.2 * c * b))) + 0.1;
        return x;
    }

    private static double[] Weight(string name, int count)
    {
        var parts = name.Split('.');
        // The norms of a residual branch are its modules 1 and 4.
        bool norm = LayerNorms.Contains(parts[^2]) || (name.Contains("dconv") && parts[^2] is "1" or "4" && parts[^4] == "layers");
        return BandSplitRNNReference.Weight(name, count, parts[^1] == "scale" || (parts[^1] == "weight" && norm));
    }

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch parameter by name and size.</summary>
    internal static void Load(HTDemucsNetworkLayer<double> network, Func<string, int, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        void Norm(LayerNormalizationLayer<double> layer, string name)
        {
            int channels = layer.GetParameters().Length / 2;
            layer.SetParameters(new Vector<double>(of(name + ".weight", channels).Concat(of(name + ".bias", channels)).ToArray()));
        }

        // Torch keeps a dense weight as [out, in]; some of our layers hold a few rows of one.
        void Linear(DenseLayer<double> layer, int inputs, string weight, string bias, int first = 0, int all = 0)
        {
            int outputs = layer.GetParameters().Length / (inputs + 1);
            if (all == 0) all = outputs;
            double[] w = of(weight, all * inputs), b = of(bias, all);
            layer.SetParameters(new Vector<double>(Enumerable.Range(0, inputs * outputs)
                .Select(k => w[((first + (k % outputs)) * inputs) + (k / outputs)]).Concat(b.Skip(first).Take(outputs)).ToArray()));
        }

        string[] names = ["encoder", "decoder", "tencoder", "tdecoder"];
        for (int n = 0; n < names.Length; n++)
            for (int i = 0; i < network.Levels[n].Length; i++)
            {
                var level = network.Levels[n][i];
                string at = $"{names[n]}.{i}.", conv = at + (n % 2 == 0 ? "conv" : "conv_tr");
                Set(level.Weights[0], conv + ".weight");
                Set(level.Weights[1], conv + ".bias");
                Set(level.Weights[2], at + "rewrite.weight");
                Set(level.Weights[3], at + "rewrite.bias");
                string[] parts = ["0.weight", "0.bias", "1.weight", "1.bias", "3.weight", "3.bias", "4.weight", "4.bias", "6.scale"];
                for (int r = 0; r < level.Residuals.Count; r++)
                    for (int p = 0; p < parts.Length; p++) Set(level.Residuals[r].Weights[p], $"{at}dconv.layers.{r}.{parts[p]}");
            }

        Set(network.Embedding, "freq_emb.embedding.weight");
        int width = network.Norms[0].GetParameters().Length / 2;
        string[] resize = ["channel_upsampler", "channel_downsampler", "channel_upsampler_t", "channel_downsampler_t"];
        for (int i = 0; i < network.Resize.Count; i++)
            Linear(network.Resize[i], i % 2 == 0 ? network.Levels[0][^1].Weights[1].Length : width, resize[i] + ".weight", resize[i] + ".bias");
        Norm(network.Norms[0], "crosstransformer.norm_in");
        Norm(network.Norms[1], "crosstransformer.norm_in_t");
        for (int d = 0; d < 2; d++)
            for (int i = 0; i < network.Transformers[d].Length; i++)
            {
                var layer = network.Transformers[d][i];
                string at = $"crosstransformer.layers{(d == 0 ? "" : "_t")}.{i}.", attention = at + (layer.Cross ? "cross_attn." : "self_attn.");
                for (int k = 0; k < layer.Norms.Count; k++) Norm(layer.Norms[k], $"{at}norm{k + 1}");
                Linear(layer.Linears[0], width, attention + "in_proj_weight", attention + "in_proj_bias", 0, 3 * width);
                Linear(layer.Linears[1], width, attention + "in_proj_weight", attention + "in_proj_bias", width, 3 * width);
                Linear(layer.Linears[2], width, attention + "out_proj.weight", attention + "out_proj.bias");
                Linear(layer.Linears[3], width, at + "linear1.weight", at + "linear1.bias");
                Linear(layer.Linears[4], 4 * width, at + "linear2.weight", at + "linear2.bias");
                string[] scales = ["gamma_1.scale", "gamma_2.scale", "norm_out.weight", "norm_out.bias"];
                for (int k = 0; k < scales.Length; k++) Set(layer.Scales[k], at + scales[k]);
            }
    }

    private static T[][] Snapshot<T>(HTDemucsNetworkLayer<T> network)
        => network.Levels.SelectMany(l => l).SelectMany(l => l.Weights.Concat(l.Residuals.SelectMany(r => r.Weights)))
            .Append(network.Embedding).Concat(network.Transformers.SelectMany(t => t).SelectMany(t => t.Scales)).Select(t => t.ToArray())
            .Concat(network.Resize.Select(l => l.GetParameters().ToArray())).Concat(network.Norms.Select(l => l.GetParameters().ToArray()))
            .Concat(network.Transformers.SelectMany(t => t).SelectMany(t => t.Norms.Select(l => l.GetParameters().ToArray())
                .Concat(t.Linears.Select(l => l.GetParameters().ToArray())))).ToArray();

    [Theory]
    [InlineData(1, 8)]
    [InlineData(2, 12)]
    public void Network_MatchesTheReference(int channels, int width)
    {
        using var model = Create(("NumChannels", channels), ("TransformerDim", width));
        var input = Mixture(channels);
        model.Predict(input);   // sizes the lazy layers
        Load(Network(model), Weight);

        var output = model.Predict(input);

        Assert.Equal(new[] { 2, 2 * channels, 1001 }, output.Shape.ToArray());
        var values = output.ToArray();
        var expected = channels == 1 ? Mono : Stereo;
        for (int k = 0; k < expected.Length; k++) Assert.InRange(values[k * 401 * channels] - expected[k], -1e-7, 1e-7);
    }

    [Theory]
    [InlineData(false, 384, 26899536)]
    [InlineData(true, 512, 41984456)]
    public void DefaultNetwork_HasThePublishedSize(bool decoderBranches, int width, long expected)
    {
        var o = new HTDemucsOptions();
        Assert.Equal((2, 4, 4096, 1024, 8, 4, 8, 2, 5, 384, 8), (o.NumChannels, o.NumStems, o.FftSize, o.HopLength, o.TemporalKernelSize, o.TemporalStride,
            o.ResidualCompression, o.ResidualDepth, o.NumTransformerLayers, o.TransformerDim, o.NumAttentionHeads));
        Assert.False(o.DecoderResidualBranches);
        var network = new HTDemucsNetworkLayer<float>(o.NumChannels, o.NumStems, o.FftSize, o.EncoderChannels, o.TemporalKernelSize, o.TemporalStride,
            o.ResidualCompression, o.ResidualDepth, decoderBranches, o.NumTransformerLayers, width, o.NumAttentionHeads, o.DropoutRate);
        network.SetTrainingMode(false);
        network.Forward(new Tensor<float>(new[] { 1, 2, 1024 }));
        Assert.Equal(expected, Snapshot(network).Sum(t => (long)t.Length));
    }

    [Theory]
    [InlineData(7, 4)]
    [InlineData(8, 2)]
    [InlineData(8, 5)]
    public void OtherKernelsAndStrides_KeepTheLength(int kernel, int stride)
    {
        var network = new HTDemucsNetworkLayer<double>(1, 2, 256, new[] { 4, 8 }, kernel, stride, 2, 1, true, 1, 8, 2, 0);
        network.SetTrainingMode(false);
        Assert.Equal(new[] { 2, 2, 1001 }, network.Forward(Mixture(1)).Shape.ToArray());
    }

    [Fact]
    public void Dispose_ReachesTheChildren()
    {
        var model = Create();
        model.Predict(Mixture(1));
        var network = Network(model);
        var residual = network.Levels.SelectMany(l => l).SelectMany(l => l.Residuals).First();
        network.Dispose();
        Assert.True((bool)typeof(LayerBase<double>).GetField("_disposed", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(residual)!);
        network.Dispose();
    }

    [Fact]
    public void Training_UpdatesEveryTensor()
    {
        using var model = Create(("Seed", 3), ("TransformerDim", 12));
        var input = Mixture(1, 400);
        model.Predict(input);
        var target = new Tensor<double>(new[] { 2, 2, 400 });
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 400; t++)
            {
                target[b, 0, t] = Math.Sin(0.05 * t * (b + 1));
                target[b, 1, t] = 0.3 * Math.Cos(0.41 * t);
            }

        var before = Snapshot(Network(model));
        for (int i = 0; i < 3; i++) model.Train(input, target);

        var after = Snapshot(Network(model));
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void Separation_JoinsPieces()
    {
        double[] Separated(params (string Option, object Value)[] changes)
        {
            using var model = Create(changes.Append(("Seed", (object)5)).ToArray());
            var recording = BandSplitRNNReference.Recording(905);
            var result = model.Separate(recording);
            Assert.Equal(new[] { "a", "b" }, result.Sources.Keys);
            Assert.Equal(new[] { 905 }, result.GetSource("b").Shape.ToArray());
            var rest = model.RemoveSource(recording, "a").ToArray();
            for (int t = 0; t < 905; t += 31) Assert.Equal(result.GetSource("b")[t], rest[t], 9);
            Assert.All(model.GetSourceMask(recording, "a").ToArray(), v => Assert.InRange(v, 0, 1));
            return result.GetSource("a").ToArray();
        }

        var whole = Separated();
        Assert.Equal(whole, Separated());
        var pieces = Separated(("SegmentSeconds", 0.5));
        Assert.NotEqual(whole, pieces);
        Assert.NotEqual(pieces, Separated(("SegmentSeconds", 0.5), ("SegmentOverlap", 0.5)));
        Assert.NotEqual(pieces, Separated(("SegmentSeconds", 0.5), ("SampleRate", 800)));
    }

    [Fact]
    public void ShortRecordings_KeepTheirLength()
    {
        using var model = Create();
        foreach (int samples in new[] { 1, 7, 64, 97 })
        {
            var output = model.Predict(Mixture(1, samples));
            Assert.Equal(new[] { 2, 2, samples }, output.Shape.ToArray());
            Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        }
    }

    [Fact]
    public void HopLength_IsAQuarterOfTheTransform()
    {
        Assert.Equal(64, new HTDemucsOptions { FftSize = 256 }.HopLength);
        Assert.Throws<ArgumentException>(() => Create(("HopLength", 32)));
        var copy = Assert.IsType<HTDemucsOptions>(AiDotNet.Models.CloneEngine.CopyConfiguration(new HTDemucsOptions { FftSize = 256 }));
        copy.FftSize = 512;
        Assert.Equal(128, copy.HopLength);
    }
}
