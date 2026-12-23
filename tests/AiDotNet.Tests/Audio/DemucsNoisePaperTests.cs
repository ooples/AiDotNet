using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Effects;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The Demucs denoiser (Defossez et al. 2020). The expected values come from the authors' network in torch (float64), with every
/// parameter set to a formula of its name.
/// </summary>
public class DemucsNoisePaperTests
{
    // Every 61st value of [2, 1, 301], or every 122nd of [2, 2, 301].
    private static readonly double[] MonoFourTimes =
    {
        0.028218517589785136, 0.04110307183805423, 0.04135942102487438, 0.041087814136158224, 0.041599946156125146,
        0.04033993157654555, 0.04114201702715083, 0.041510858177793396, 0.041176784987461475, 0.0417696629556545,
    };

    private static readonly double[] StereoTwice =
    {
        0.042519695363201944, 0.03413480112446897, 0.03322843675201812, 0.11181978200616503, 0.1107273770970907,
        0.04167134832383395, 0.034219068376194525, 0.03327011777203076, 0.11320275621954345, 0.1117591012765114,
    };

    private static readonly double[] MonoOnce =
    {
        0.0379223597682711, 0.04561547083257844, 0.06304272894485441, 0.028428063388325306, 0.0294052144912152,
        0.028680334233779654, 0.04645115015579537, 0.0637016023624598, 0.026541332123793962, 0.028094576560909846,
    };

    private static DemucsNoise<double> Create(params (string Option, object Value)[] changes)
        => new(new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 0), BandSplitRNNReference.Changed(new DemucsNoiseOptions
        {
            HiddenChannels = 6, Depth = 3,
        }, changes));

    private static Tensor<double> Recordings(int batch, int channels, int samples, Func<int, int, int, double> at)
    {
        var x = new Tensor<double>(new[] { batch, channels, samples });
        for (int b = 0; b < batch; b++)
            for (int c = 0; c < channels; c++)
                for (int t = 0; t < samples; t++) x[b, c, t] = at(b, c, t);
        return x;
    }

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch parameter by name and size.</summary>
    internal static void Load(DemucsNoiseNetworkLayer<double> network, Func<string, int, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        void Convolutions(IReadOnlyList<DemucsConvLayer<double>> layers, string name, int first)
        {
            for (int i = 0; i < layers.Count; i++)
            {
                string at = $"{name}.{i / 2}.{(i % 2 == 0 ? first : 2)}";
                Set(layers[i].Kernel, at + ".weight");
                Set(layers[i].Bias, at + ".bias");
            }
        }

        Convolutions(network.Encoder, "encoder", 0);
        Convolutions(network.Decoder, "decoder", 0);
        // Torch stacks the input, forget, cell and output gates and has two biases that it adds; LSTMLayer orders them forget,
        // input, cell, output, with one bias.
        int units = network.Encoder[^2].Bias.Length;
        for (int l = 0; l < network.Lstm.Count; l++)
        {
            double[] Gates(string kind, int width)
            {
                var values = of($"lstm.lstm.{kind}_l{l}", 4 * units * width);
                return new[] { 1, 0, 2, 3 }.SelectMany(g => values.Skip(g * units * width).Take(units * width)).ToArray();
            }

            network.Lstm[l].SetParameters(new Vector<double>(Gates("weight_ih", units).Concat(Gates("weight_hh", units))
                .Concat(Gates("bias_ih", 1).Zip(Gates("bias_hh", 1), (a, b) => a + b)).ToArray()));
        }
    }

    private static T[][] Snapshot<T>(DemucsNoiseNetworkLayer<T> network)
        => network.Encoder.Concat(network.Decoder).SelectMany(c => new[] { c.Kernel.ToArray(), c.Bias.ToArray() })
            .Concat(network.Lstm.Select(l => l.GetParameters().ToArray())).ToArray();

    [Theory]
    [InlineData(1, 4)]
    [InlineData(2, 2)]
    [InlineData(1, 1)]
    public void Network_MatchesTheReference(int channels, int resample)
    {
        var network = new DemucsNoiseNetworkLayer<double>(channels, 6, 3, 8, 4, 2, 2, resample);
        network.SetTrainingMode(false);
        var input = Recordings(2, channels, 301, (b, c, t) => Math.Sin((0.05 * t * (b + 1)) + c) + (0.3 * Math.Cos((0.41 * t) - (0.2 * c * b))));
        network.Forward(input);   // sizes the lazy layers
        Load(network, (name, count) => BandSplitRNNReference.Weight(name, count, false).Select(v => name.StartsWith("lstm") ? v : 1.5 * v).ToArray());

        var output = network.Forward(input);

        Assert.Equal(new[] { 2, channels, 301 }, output.Shape.ToArray());
        var values = output.ToArray();
        var expected = channels == 2 ? StereoTwice : resample == 4 ? MonoFourTimes : MonoOnce;
        for (int k = 0; k < expected.Length; k++) Assert.InRange(values[k * 61 * channels] - expected[k], -1e-9, 1e-9);
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        Tensor<double> Signal(int s) => Recordings(2, 1, 3000, (b, _, t)
            => Math.Sin((0.05 * (s + 1) * t) + b) + (0.4 * Math.Sin(0.00007 * (s + 1) * t * t)) + (0.2 * Math.Sin((2.1 * t) + s)));
        Assert.Equal(8.000128874925796, new DemucsNoiseLoss<double>().ComputeTapeLoss(Signal(0), Signal(1)).ToArray()[0], 7);

        // The loss of vectors is the same one, for one recording.
        Tensor<double> one = Recordings(1, 1, 3000, (_, _, t) => Math.Sin(0.05 * t)), other = Recordings(1, 1, 3000, (_, _, t) => Math.Cos(0.3 * t));
        var loss = new DemucsNoiseLoss<double>();
        Assert.Equal(loss.ComputeTapeLoss(one, other).ToArray()[0], loss.CalculateLoss(new Vector<double>(one.ToArray()), new Vector<double>(other.ToArray())), 9);
        Assert.ThrowsAny<ArgumentException>(() => loss.CalculateLoss(new Vector<double>(5), new Vector<double>(4)));
    }

    [Fact]
    public void Chunks_ComeOutAsTheRecording()
    {
        using var model = Create();
        SpectrumEnhancerSizes.AssertStreams(model, BandSplitRNNReference.Recording(1200));

        using var stereo = Create(("NumChannels", 2));
        var recording = new Tensor<double>(new[] { 2, 1200 });
        for (int t = 0; t < 1200; t++) (recording[0, t], recording[1, t]) = (Math.Sin(0.05 * t), Math.Cos(0.3 * t));
        var chunk = stereo.ProcessChunk(recording);
        Assert.Equal(new[] { 2, 1200 - stereo.LatencySamples }, chunk.Shape.ToArray());
        var whole = stereo.Enhance(recording);
        for (int t = 0; t < chunk.Shape[1]; t += 7) Assert.Equal(whole[1, t], chunk[1, t], 9);
    }

    [Fact]
    public void DefaultNetwork_HasTheReferenceSize()
    {
        var o = new DemucsNoiseOptions();
        Assert.Equal((1, 48, 5, 8, 4, 2, 2, 4), (o.NumChannels, o.HiddenChannels, o.Depth, o.KernelSize, o.Stride, o.ChannelGrowth, o.NumLSTMLayers, o.Resample));
        Assert.Equal(597, DemucsNoiseNetworkLayer<float>.ValidLength(1, o.Depth, o.KernelSize, o.Stride, o.Resample));
        var network = new DemucsNoiseNetworkLayer<float>(o.NumChannels, o.HiddenChannels, o.Depth, o.KernelSize, o.Stride, o.ChannelGrowth, o.NumLSTMLayers, o.Resample);
        network.SetTrainingMode(false);
        network.Forward(new Tensor<float>(new[] { 1, 1, 597 }));

        // Torch's LSTMs have a second bias per gate, which it adds to the first.
        const long SecondBiases = 2 * 4 * 768;
        Assert.Equal(18867937 - SecondBiases, Snapshot(network).Sum(t => (long)t.Length));
    }

    [Fact]
    public void Training_UpdatesEveryTensor()
    {
        using var model = Create(("Seed", 3));
        var noisy = Recordings(2, 1, 900, (b, _, t) => Math.Sin((0.05 * t) + b) + (0.4 * Math.Sin(2.3 * t * (b + 1))));
        var clean = Recordings(2, 1, 900, (b, _, t) => Math.Sin((0.05 * t) + b));
        model.Predict(noisy);
        var network = Assert.IsType<DemucsNoiseNetworkLayer<double>>(Assert.Single(model.Layers));
        var before = Snapshot(network);

        for (int i = 0; i < 3; i++) model.Train(noisy, clean);

        var after = Snapshot(network);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void Enhance_KeepsTheShapeAndBlends()
    {
        using var model = Create();
        var noisy = BandSplitRNNReference.Recording(405);
        var clean = model.Enhance(noisy);
        Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
        Assert.All(clean.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.Equal(clean.ToArray(), model.Enhance(noisy.Reshape(new[] { 1, 405 })).ToArray());

        model.EnhancementStrength = 0.25;
        var blended = model.Enhance(noisy).ToArray();
        for (int t = 0; t < 405; t += 7) Assert.Equal((0.25 * clean.ToArray()[t]) + (0.75 * noisy[t]), blended[t], 9);

        model.EnhancementStrength = 1;
        Assert.All(model.Enhance(new Tensor<double>(new[] { 405 })).ToArray(), v => Assert.InRange(v, -1e-6, 1e-6));
    }

    [Fact]
    public void Stereo_NeedsTwoChannels()
    {
        using var model = Create(("NumChannels", 2));
        Assert.Equal(new[] { 2, 300 }, model.Enhance(new Tensor<double>(new[] { 2, 300 })).Shape.ToArray());
        Assert.Throws<ArgumentException>(() => model.Enhance(new Tensor<double>(new[] { 3, 300 })));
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
}
