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
/// FullSubNet+ (Chen et al. 2022). The expected values come from the authors' code, github.com/RookieJunChen/FullSubNet-plus, in torch
/// (float64) with 17 frequencies and every parameter set to a formula of its name.
/// </summary>
public class FullSubNetPlusPaperTests
{
    // Every 83rd value of [2, 2, 17, 12].
    private static readonly double[] Mask =
    {
        -0.2540831018921419, -0.38355430590186285, -0.6025146055624013, -0.002357408114782744, 0.08336694544182797,
        -0.2629521198536466, -0.22508636014983338, -0.27917294236336704, -0.05484150353587585, 0.0013135637855959392,
    };

    private static readonly double[] Clean =
    {
        -0.2726924572959583, 0.23101029661714667, 0.248137857762376, 0.16295164787663008, 0.21940104178429753,
        0.29124791095395325, 0.17172704797816069, -0.23834978838815507, 0.24021843214043384, 0.34989098965353,
    };

    private static FullSubNetPlus<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new FullSubNetPlusOptions
        {
            FftSize = 32, HopLength = 16, FullBandHiddenSize = 12, SubBandHiddenSize = 6, NumNeighborSubBands = 3, SampleRate = 1000,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
    }

    private static FullSubNetNetworkLayer<double> Network(FullSubNetPlus<double> model) => Assert.IsType<FullSubNetNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Mixture(double shift, int batch, int frames = 12)
    {
        var x = new Tensor<double>(new[] { batch, 2, 17, frames });
        for (int b = 0; b < batch; b++)
            for (int c = 0; c < 2; c++)
                for (int k = 0; k < 17; k++)
                    for (int t = 0; t < frames; t++)
                        x[b, c, k, t] = 0.5 + Math.Sin((0.3 * t * (b + 1)) + (0.7 * c) + (0.21 * k) + shift) + (0.2 * Math.Cos((1.3 * t * (c + 1)) - (0.4 * k)));
        return x;
    }

    // Weights that spread the masks; the norms' gains and the slopes stay near one.
    private static double[] Weight(string name, int count)
    {
        bool gain = name.Contains("prelu") || (name.Contains(".norm") && name.EndsWith("weight"));
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch parameter by name and size.</summary>
    internal static void Load(FullSubNetNetworkLayer<double> network, Func<string, int, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        // [in, out] here and [out, in] in torch.
        void Linear(DenseLayer<double> layer, string name)
        {
            var kernel = layer.GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = of(name + ".weight", inputs * outputs);
            layer.SetParameters(new Vector<double>(Enumerable.Range(0, w.Length).Select(k => w[((k % outputs) * inputs) + (k / outputs)])
                .Concat(of(name + ".bias", outputs)).ToArray()));
        }

        string[] kinds = { "", "_real", "_imag" }, scales = { "small", "middle", "large" }, linears = { "feature_concate_fc", "fc1", "fc2" };
        string[] parts =
        {
            "conv1x1.weight", "conv1x1.bias", "prelu1.weight", "norm1.weight", "norm1.bias", "depthwise_conv.weight", "depthwise_conv.bias",
            "prelu2.weight", "norm2.weight", "norm2.bias", "sconv.weight", "sconv.bias",
        };
        int depth = network.Blocks.Count / 3;
        for (int e = 0; e < 3; e++)
        {
            for (int i = 0; i < 3; i++)
            {
                Set(network.Attention[e].Scales[i].Weights[0], $"channel_attention{kinds[e]}.{scales[i]}Conv1d.0.weight");
                Set(network.Attention[e].Scales[i].Weights[1], $"channel_attention{kinds[e]}.{scales[i]}Conv1d.0.bias");
                Linear(network.Attention[e].Linears[i], $"channel_attention{kinds[e]}.{linears[i]}");
            }

            for (int i = 0; i < depth; i++)
                for (int p = 0; p < parts.Length; p++)
                    Set(network.Blocks[(e * depth) + i].Weights[p], $"fb_model{kinds[e]}.sequence_model.{i}.{parts[p]}");
            Linear(network.Projections[e], $"fb_model{kinds[e]}.fc_output_layer");
        }

        int units = network.Output.GetTrainableParameters()[0].Shape[0];
        for (int l = 0; l < network.Lstm.Count; l++)
        {
            int inputs = l > 0 ? units : (network.Lstm[0].GetParameters().Length / (4 * units)) - units - 1;
            double[] Gates(string kind, int width)
            {
                var values = of($"sb_model.sequence_model.{kind}_l{l}", 4 * units * width);
                return new[] { 1, 0, 2, 3 }.SelectMany(g => values.Skip(g * units * width).Take(units * width)).ToArray();
            }

            network.Lstm[l].SetParameters(new Vector<double>(Gates("weight_ih", inputs).Concat(Gates("weight_hh", units))
                .Concat(Gates("bias_ih", 1).Zip(Gates("bias_hh", 1), (a, b) => a + b)).ToArray()));
        }

        Linear(network.Output, "sb_model.fc_output_layer");
    }

    private static T[][] Snapshot<T>(FullSubNetNetworkLayer<T> network)
        => network.Attention.SelectMany(a => a.Scales.SelectMany(s => s.Weights.Select(w => w.ToArray())).Concat(a.Linears.Select(l => l.GetParameters().ToArray())))
            .Concat(network.Blocks.SelectMany(b => b.Weights.Select(w => w.ToArray()))).Concat(network.Projections.Select(l => l.GetParameters().ToArray()))
            .Concat(network.Lstm.Select(l => l.GetParameters().ToArray())).ToArray();

    [Fact]
    public void MaskAndSpectrogram_MatchTheReference()
    {
        using var model = Create();
        var input = Mixture(0, 2);
        model.Predict(input);   // sizes the lazy layers
        Load(Network(model), Weight);

        var clean = model.Predict(input).ToArray();
        Network(model).SetTrainingMode(false);
        var mask = Network(model).Forward(input);

        Assert.Equal(new[] { 2, 2, 17, 12 }, mask.Shape.ToArray());
        for (int k = 0; k < Mask.Length; k++) Assert.InRange(mask.ToArray()[k * 83] - Mask[k], -1e-7, 1e-7);
        for (int k = 0; k < Clean.Length; k++) Assert.InRange(clean[k * 83] - Clean[k], -1e-7, 1e-7);
    }

    [Fact]
    public void TrainingLoss_MatchesTheReference()
    {
        // Three recordings, of which the sub-band network gets every other frequency.
        using var model = Create();
        var input = Mixture(0, 3);
        model.Predict(input);
        Load(Network(model), Weight);
        model.SetTrainingMode(true);

        var output = model.ForwardForTraining(input);

        Assert.Equal(new[] { 3, 4, 8, 12 }, output.Shape.ToArray());
        Assert.Equal(0.4196510934002069, new FullSubNetPlusLoss<double>(2).ComputeTapeLoss(output, Mixture(1.3, 3)).ToArray()[0], 7);
    }

    [Fact]
    public void DefaultNetwork_HasTheReleasedSize()
    {
        var o = new FullSubNetPlusOptions();
        Assert.Equal((512, 256, 257, 512, 2, 384, 2, 15, 2, 2), (o.FftSize, o.HopLength, o.NumFreqBins, o.FullBandHiddenSize, o.FullBandLayers,
            o.SubBandHiddenSize, o.SubBandLayers, o.NumNeighborSubBands, o.LookAheadFrames, o.TrainingBandGroups));
        Assert.Equal(new[] { 3, 5, 10 }, o.AttentionKernelSizes);
        var network = new FullSubNetNetworkLayer<float>(o.NumFreqBins, o.FullBandHiddenSize, o.FullBandLayers, o.AttentionKernelSizes, true,
            o.NumNeighborSubBands, o.SubBandHiddenSize, o.SubBandLayers, o.LookAheadFrames, o.TrainingBandGroups);
        network.SetTrainingMode(false);
        network.Forward(new Tensor<float>(new[] { 1, 2, 257, 1 }));

        // Torch's LSTMs have two biases per unit and gate that only act as their sum.
        Assert.Equal(8675102, Snapshot(network).Sum(t => (long)t.Length) + (2 * 4 * 384));
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(true, 3)]
    [InlineData(false, 1)]
    public void Training_UpdatesEveryTensor(bool complex, int batch)
    {
        using var model = Create(("Seed", 3), ("UseComplexSpectrogram", complex), ("SubBandHiddenSize", 16));
        model.Predict(Mixture(0, batch));
        var before = Snapshot(Network(model));

        for (int i = 0; i < 3; i++) model.Train(Mixture(0, batch), Mixture(1.3, batch));

        var after = Snapshot(Network(model));
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void TrainingBandGroups_ChangeLargeBatches()
    {
        int Bands(int groups, int batch)
        {
            using var model = Create(("TrainingBandGroups", groups));
            model.SetTrainingMode(true);
            return model.ForwardForTraining(Mixture(0, batch)).Shape[2];
        }

        Assert.Equal((17, 17, 8, 5), (Bands(1, 3), Bands(2, 2), Bands(2, 3), Bands(3, 4)));
    }

    [Fact]
    public void WithoutAttention_CopiesGiveTheSameResult()
    {
        using var model = Create(("UseChannelAttention", false));
        var expected = model.Predict(Mixture(0, 1)).ToArray();
        Assert.Empty(Network(model).Attention);
        using var copy = Assert.IsType<FullSubNetPlus<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Mixture(0, 1)).ToArray());
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Enhanced(params (string Option, object Value)[] changes)
        {
            using var model = Create(changes.Append(("Seed", (object)5)).ToArray());
            var clean = model.Enhance(BandSplitRNNReference.Recording(405));
            Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
            return clean.ToArray();
        }

        var expected = Enhanced();
        Assert.Equal(expected, Enhanced());
        Assert.NotEqual(expected, Enhanced(("HopLength", 8)));
        Assert.NotEqual(expected, Enhanced(("EnhancementStrength", 0.5)));
    }

    [Fact]
    public void StrengthAndNoiseProfile_ChangeTheResult()
    {
        using var model = Create();
        SpectrumEnhancerSizes.AssertStrengthAndProfile(model);
    }

    [Fact]
    public void ShortRecordings_KeepTheirLength()
    {
        using var model = Create();
        foreach (int samples in new[] { 1, 20, 33 })
        {
            var clean = model.Enhance(BandSplitRNNReference.Recording(samples));
            Assert.Equal(samples, clean.Length);
            Assert.All(clean.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        }
    }

    [Fact]
    public void MoreNeighborsThanFrequencies_AreRefused()
        => Assert.Throws<ArgumentOutOfRangeException>(() => Create(("NumNeighborSubBands", 17)));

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
