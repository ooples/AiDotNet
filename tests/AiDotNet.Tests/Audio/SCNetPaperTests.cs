using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>SCNet (Tong et al. 2024) against the authors' code, <c>starrytong/SCNet</c>.</summary>
public class SCNetPaperTests
{
    // torch 2.16 (float64): the authors' SCNet with dims [4, 8, 12], a 64-point FFT, hop 16, two dual-path layers and two
    // sources, every parameter set to Weight(its name). First its network on Mixture() as [2, 4, 33, 8], every 457th value of
    // [2, 8, 33, 8]; then the whole model on Recording(300), every 133rd value of [2, 2, 300].
    private static readonly double[] ExpectedSpectrograms =
    {
        0.9334152856425562, -1.5658937854281925, 2.2477895255564406,
        0.8538218956107719, 0.43008416532936655, 0.546382915948978,
        2.333565346346155, -0.8375575539570379, -0.47258056470099086,
        0.31743824921409547,
    };

    private static readonly double[] ExpectedAudio =
    {
        0.1811323531047031, -0.08376296633694807, 0.324061414182948,
        0.08902237501856065, 0.005214277153666652, 0.17408304903992025,
        -0.11360224247630432, -0.6714294254965212, -0.007629815962370751,
        -0.4404127231915995,
    };

    private static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        var part = name.Split('.');
        bool gain = part[part.Length - 1] == "weight"
            && (part.Contains("norm_layers") || (part.Contains("layers") && part[part.Length - 2] is "0" or "4"));
        return Enumerable.Range(0, count).Select(k => (gain ? 1.0 : 0.0) + ((gain ? 0.2 : 0.3)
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

    private static SCNetOptions Small() => new()
    {
        FftSize = 64, HopLength = 16, Channels = new[] { 8, 12 }, NumDualPathLayers = 2, NumStems = 2, Sources = new[] { "a", "b" },
    };

    private static SCNet<double> Model(SCNetOptions options)
        => new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);

    private static SCNetNetworkLayer<double> Network(SCNet<double> model)
        => Assert.IsType<SCNetNetworkLayer<double>>(Assert.Single(model.Layers));

    /// <summary>Sets every weight of a model that has already run once, by the authors' parameter names.</summary>
    internal static void Load(SCNet<double> model, Func<string, int, double[]> weight)
    {
        var network = Network(model);
        void Set(LayerBase<double> layer, string name, int bias)
        {
            if (layer is NormedConv1DLayer<double> conv)
            {
                conv.LoadTorchWeights(weight(name + ".weight", conv.TorchWeightShape.Aggregate((x, y) => x * y)), null, weight(name + ".bias", bias));
                return;
            }

            int count = layer.GetParameters().Length;
            layer.SetParameters(new Vector<double>(weight(name + ".weight", count - bias).Concat(weight(name + ".bias", bias)).ToArray()));
        }

        // Torch stacks the input, forget, cell and output gates and has two biases that it adds; LSTMLayer orders them
        // forget, input, cell, output and has one.
        void Lstm(LSTMLayer<double> layer, string name, string direction, int input, int units)
        {
            var order = new[] { 1, 0, 2, 3 };
            double[] Gates(string kind, int width)
            {
                var values = weight($"{name}.{kind}_l0{direction}", 4 * units * width);
                return order.SelectMany(g => values.Skip(g * units * width).Take(units * width)).ToArray();
            }

            layer.SetParameters(new Vector<double>(Gates("weight_ih", input).Concat(Gates("weight_hh", units))
                .Concat(Gates("bias_ih", 1).Zip(Gates("bias_hh", 1), (a, b) => a + b)).ToArray()));
        }

        void Path((GroupNormalizationLayer<double> Norm, OnsetsAndFramesBiLstmLayer<double> Lstm, DenseLayer<double> Out) path, string name, int index)
        {
            int channels = path.Norm.GetParameters().Length / 2;
            Set(path.Norm, $"{name}.norm_layers.{index}", channels);
            int inputs = (path.Out.GetParameters().Length / channels) - 1, units = inputs / 2;
            Lstm(path.Lstm.Ahead, $"{name}.lstm_layers.{index}", "", channels, units);
            Lstm(path.Lstm.Behind, $"{name}.lstm_layers.{index}", "_reverse", channels, units);
            // [in, out] here and [out, in] in torch.
            var w = weight($"{name}.linear_layers.{index}.weight", inputs * channels);
            path.Out.SetParameters(new Vector<double>(Enumerable.Range(0, inputs * channels)
                .Select(k => w[((k % channels) * inputs) + (k / channels)]).Concat(weight($"{name}.linear_layers.{index}.bias", channels)).ToArray()));
        }

        int blocks = network.Mix.Count;
        for (int i = 0; i < blocks; i++)
        {
            for (int b = 0; b < 3; b++)
            {
                var down = network.Down[(i * 3) + b];
                Set(down, $"encoder.{i}.SDlayer.convs.{b}", down.OutputChannels);
                var up = network.Up[(i * 3) + b];
                Set(up, $"decoder.{blocks - 1 - i}.1.convtrs.{b}", up.OutputChannels);
                var layers = network.Modules[(i * 3) + b].WeightedLayers().ToArray();
                for (int l = 0; l < layers.Length; l++)
                {
                    int bias = layers[l] is NormedConv1DLayer<double> conv ? conv.OutputChannels : layers[l].GetParameters().Length / 2;
                    Set(layers[l], $"encoder.{i}.conv_modules.{b}.layers.{l / 5}.{new[] { 0, 1, 3, 4, 6 }[l % 5]}", bias);
                }
            }

            int width = network.Down[i * 3].OutputChannels;
            Set(network.Mix[i], $"encoder.{i}.globalconv", width);
            Set(network.Fuse[i], $"decoder.{blocks - 1 - i}.0.conv", 2 * width);
        }

        for (int i = 0; i < network.DualPath.Count; i++)
        {
            Path(network.DualPath[i].FrequencyPath, $"separation_net.dp_modules.{i}", 0);
            Path(network.DualPath[i].TimePath, $"separation_net.dp_modules.{i}", 1);
        }
    }

    private static SCNet<double> Loaded(SCNetOptions options)
    {
        var model = Model(options);
        model.Predict(new Tensor<double>(new[] { 1, 2 * options.AudioChannels, options.NumFreqBins, 4 }));   // sizes the lazy layers
        Load(model, Weight);
        return model;
    }

    [Fact]
    public void Spectrograms_MatchTheAuthorsNetwork()
    {
        using var model = Loaded(Small());

        var output = model.Predict(Mixture());

        Assert.Equal(new[] { 2, 8, 33, 8 }, output.Shape.ToArray());
        var values = output.ToArray();
        for (int k = 0; k < ExpectedSpectrograms.Length; k++) Assert.Equal(ExpectedSpectrograms[k], values[k * 457], 8);
    }

    [Fact]
    public void Separation_MatchesTheAuthorsModel()
    {
        using var model = Loaded(Small());

        var result = model.Separate(Recording(300));

        Assert.Equal(new[] { 2, 300 }, result.GetSource("b").Shape.ToArray());
        var values = result.GetSource("a").ToArray().Concat(result.GetSource("b").ToArray()).ToArray();
        for (int k = 0; k < ExpectedAudio.Length; k++) Assert.Equal(ExpectedAudio[k], values[k * 133], 7);
    }

    [Fact]
    public void DefaultModel_HasThePublishedSize()
    {
        // The authors' default has 10,578,768 parameters. Torch keeps two biases for every LSTM gate and adds them; this
        // network keeps their sum: 4 gates x 2 directions x 2 paths fewer for each of the 3 x (128 + 256) units.
        var model = Model(new SCNetOptions());
        model.Predict(new Tensor<double>(new[] { 1, 4, 2049, 2 }));
        Assert.Equal(10_578_768 - (16 * 3 * (128 + 256)), Network(model).WeightedLayers()
            .SelectMany(l => l is SCNetConvolutionModuleLayer<double> module ? module.WeightedLayers() : new[] { l }).Sum(l => l is NormedConv1DLayer<double> conv
            ? conv.GetTrainableParameters().Sum(p => p.Length) : l.GetParameters().Length));
    }

    [Fact]
    public void Channels_FollowTheLastWidth()
    {
        Assert.Equal(new[] { 32, 64, 128 }, new SCNetOptions().Channels);
        Assert.Equal(new[] { 64, 128, 256 }, new SCNetOptions { CompressionDim = 256 }.Channels);
        Assert.Equal(new[] { 8, 12 }, new SCNetOptions(Small()).Channels);
        Assert.Equal(2049, new SCNetOptions().NumFreqBins);
    }

    [Fact]
    public void KernelsLongerThanTheirStride_KeepTheBands()
    {
        var options = Small();
        options.FftSize = 256;
        options.BandKernels = new[] { 3, 5, 16 };
        using var model = Model(options);
        Assert.Equal(new[] { 1, 8, 129, 7 }, model.Predict(new Tensor<double>(new[] { 1, 4, 129, 7 })).Shape.ToArray());
    }

    [Theory]
    [InlineData(3)]
    [InlineData(6)]
    public void DefaultLayers_HaveTheAskedForBlocks(int blocks)
    {
        var network = Assert.IsType<SCNetNetworkLayer<float>>(Assert.Single(
            AiDotNet.Helpers.LayerHelper<float>.CreateDefaultSCNetLayers(compressionDim: 64, numEncoderBlocks: blocks, numStems: 2)));
        Assert.Equal(blocks, network.GetMetadata()["Channels"].Split(',').Length);
        Assert.Equal(new[] { 1, 8, 1025, 4 }, network.Forward(new Tensor<float>(new[] { 1, 4, 1025, 4 })).Shape.ToArray());
    }

    [Fact]
    public void LongRecordings_NeverReachTheNetworkWhole()
    {
        int longest = 0;
        var separation = new SpectrogramSeparation<double>(new AiDotNet.Diffusion.Audio.ShortTimeFourierTransform<double>(64, 16), 16, x =>
        {
            longest = Math.Max(longest, x.Shape[3]);
            return x;
        }, new[] { "a" }, 1, 2, 100, 1, 0.5, 1, fade: true, evenFrames: false);

        var recording = Recording(1000);
        var mask = separation.Mask(recording, "a");
        Assert.True(longest < 20, $"The network read {longest} frames.");
        Assert.Equal(new[] { 1 + (1000 / 16), 33 }, mask.Shape.ToArray());
        // This network returns its input, so the pieces join to the recording.
        var joined = separation.Separate(recording).GetSource("a");
        for (int t = 0; t < 1000; t += 7) Assert.InRange(joined[1, t] - recording[1, t], -1e-8, 1e-8);
    }

    [Fact]
    public void Remix_KeepsTheChannels()
    {
        using var model = Loaded(Small());
        var result = model.Separate(Recording(300));
        var mix = model.Remix(result, new Dictionary<string, double> { ["a"] = 0.5 });
        Assert.Equal(new[] { 2, 300 }, mix.Shape.ToArray());
        for (int t = 0; t < 300; t += 17) Assert.Equal((0.5 * result.GetSource("a")[1, t]) + result.GetSource("b")[1, t], mix[1, t], 9);

        // Sources of other shapes add what fits.
        var odd = new AiDotNet.Interfaces.SourceSeparationResult<double>
        {
            Sources = new Dictionary<string, Tensor<double>> { ["a"] = new(new[] { 2, 300 }), ["b"] = new(new[] { 3, 200 }) },
            OriginalMix = Recording(300), SampleRate = 100, Duration = 3,
        };
        odd.Sources["a"][0, 0] = 1;
        odd.Sources["b"][0, 0] = 2;
        var oddMix = model.Remix(odd, new Dictionary<string, double> { ["b"] = 0.5 });
        Assert.Equal(new[] { 2, 300 }, oddMix.Shape.ToArray());
        Assert.Equal(2, oddMix[0, 0], 9);
    }

    [Fact]
    public void OddFrameCounts_KeepTheirLength()
    {
        using var model = Loaded(Small());
        Assert.Equal(new[] { 1, 8, 33, 7 }, model.Predict(Mixture(1, 7)).Shape.ToArray());
    }

    [Fact]
    public void Loss_IsTheMeanOfTheSourcesRootMeanSquareErrors()
    {
        var predicted = new Tensor<double>(new[] { 1, 4, 1, 1 });
        var target = new Tensor<double>(new[] { 1, 4, 1, 1 });
        predicted[0, 0, 0, 0] = 3;
        predicted[0, 1, 0, 0] = 1;
        predicted[0, 2, 0, 0] = 2;
        predicted[0, 3, 0, 0] = -2;
        var loss = new SCNetLoss<double>(2);
        Assert.Equal((Math.Sqrt(5) + 2) / 2, loss.ComputeTapeLoss(predicted, target).ToArray()[0], 12);
        Assert.Equal((Math.Sqrt(5) + 2) / 2, loss.CalculateLoss(new Vector<double>(predicted.ToArray()), new Vector<double>(target.ToArray())), 12);
    }

    [Fact]
    public void Training_UpdatesEveryLayer()
    {
        using var model = Model(Small());
        var input = Mixture();
        model.Predict(input);
        var target = new Tensor<double>(new[] { 2, 8, 33, 8 });
        for (int i = 0; i < target.Length; i++) target[i / 2112, i / 264 % 8, i / 8 % 33, i % 8] = 0.5 * Math.Sin(0.37 * i);
        double[][] Snapshot() => Network(model).WeightedLayers().Select(l => l.GetParameters().ToArray()).ToArray();
        var before = Snapshot();

        for (int i = 0; i < 3; i++) model.Train(input, target);

        var after = Snapshot();
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"weighted layer {l} did not train");
    }

    [Fact]
    public void WeightDecay_ChangesTraining()
    {
        double[] Trained(double decay)
        {
            var options = Small();
            options.WeightDecay = decay;
            using var model = Loaded(options);
            for (int i = 0; i < 3; i++) model.Train(Mixture(), new Tensor<double>(new[] { 2, 8, 33, 8 }));
            // Not the parameters: the convolutions carry random buffers this network does not use.
            return model.Predict(Mixture()).ToArray();
        }

        Assert.NotEqual(Trained(0), Trained(0.5));
        Assert.Equal(Trained(0.5), Trained(0.5));
    }

    [Fact]
    public void MonoRecordings_AreCopiedToBothChannels()
    {
        using var model = Loaded(Small());
        var stereo = new Tensor<double>(new[] { 2, 300 });
        var mono = new Tensor<double>(new[] { 300 });
        for (int t = 0; t < 300; t++) mono[t] = stereo[0, t] = stereo[1, t] = Recording(300)[0, t];

        var expected = model.Separate(stereo).GetSource("a");
        var result = model.Separate(mono);

        Assert.Equal(new[] { 300 }, result.GetSource("a").Shape.ToArray());
        for (int t = 0; t < 300; t += 17) Assert.Equal((expected[0, t] + expected[1, t]) / 2, result.GetSource("a")[t], 9);
        var rest = model.RemoveSource(mono, "a");
        for (int t = 0; t < 300; t += 17) Assert.Equal(result.GetSource("b")[t], rest[t], 9);
        var mask = model.GetSourceMask(mono, "b");
        Assert.Equal(33, mask.Shape[1]);
        Assert.All(mask.ToArray(), v => Assert.InRange(v, 0.0, 1.0));
    }

    [Fact]
    public void AudioOptions_ChangeTheSeparation()
    {
        var recording = Recording(400);
        double[] Separated(Action<SCNetOptions>? change)
        {
            var options = Small();
            options.SampleRate = 100;
            options.SegmentSeconds = 2;
            change?.Invoke(options);
            using var model = Loaded(options);
            return model.Separate(recording).GetSource("a").ToArray();
        }

        var expected = Separated(null);
        Assert.NotEqual(expected, Separated(o => o.SampleRate = 150));
        Assert.NotEqual(expected, Separated(o => o.FftSize = 128));
        Assert.NotEqual(expected, Separated(o => o.HopLength = 8));
        Assert.NotEqual(expected, Separated(o => o.SegmentSeconds = 3));
        Assert.NotEqual(expected, Separated(o => o.SegmentOverlap = 0.5));
    }
}
