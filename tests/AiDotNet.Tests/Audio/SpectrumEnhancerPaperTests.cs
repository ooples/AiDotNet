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
/// Weights shared by the CMGAN and MP-SENet tests. The expected values come from the authors' code, github.com/ruizhecao96/CMGAN and
/// github.com/yxlu-0102/MP-SENet, in torch (float64) with every parameter set to a formula of its name.
/// </summary>
internal static class SpectrumEnhancerReference
{
    internal static SpectrumEnhancerNetworkLayer<double> Network(AudioNeuralNetworkBase<double> model)
        => Assert.IsType<SpectrumEnhancerNetworkLayer<double>>(Assert.Single(model.Layers));

    /// <summary>The reference's value of a parameter; one-dimensional weights are gains around 1, except where the name says PReLU.</summary>
    internal static double[] Weight(string name, int count, bool vector)
        => BandSplitRNNReference.Weight(name, count,
            (vector && name.EndsWith("weight") && !name.Contains("prelu")) || name.EndsWith("running_var") || name.EndsWith("slope"));

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch parameter by name, size and whether it has one dimension.</summary>
    internal static void Load(SpectrumEnhancerNetworkLayer<double> network, Func<string, int, bool, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length, to.Rank == 1).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        void Norm(LayerBase<double> layer, string name)
        {
            int channels = layer.GetParameters().Length / 2;
            layer.SetParameters(new Vector<double>(of(name + ".weight", channels, true).Concat(of(name + ".bias", channels, true)).ToArray()));
        }

        void Conv(EnhancementConvLayer<double> layer, string conv, string norm = "", string slope = "")
        {
            Set(layer.Kernel, conv + ".weight");
            Set(layer.Bias, conv + ".bias");
            if (layer.Norm is not { } n) return;
            Norm(n, norm);
            Set(layer.Slope, slope + ".weight");
        }

        // [in, out] here and [out, in] in torch.
        double[] Turned(double[] w, int inputs, int outputs)
            => Enumerable.Range(0, inputs * outputs).Select(k => w[((k % outputs) * inputs) + (k / outputs)]).ToArray();
        void Linear(DenseLayer<double> layer, string name, char separator = '.')
        {
            var kernel = layer.GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = Turned(of($"{name}{separator}weight", inputs * outputs, false), inputs, outputs);
            bool bias = layer.GetParameters().Length > w.Length;
            layer.SetParameters(new Vector<double>(bias ? w.Concat(of($"{name}{separator}bias", outputs, true)).ToArray() : w));
        }

        bool phase = network.Transformers.Count > 0;
        void Dense(IReadOnlyList<EnhancementConvLayer<double>> layers, int start, string name)
        {
            for (int i = 0; i < 4; i++)
                if (phase) Conv(layers[start + i], $"{name}.dense_block.{i}.1", $"{name}.dense_block.{i}.2", $"{name}.dense_block.{i}.3");
                else Conv(layers[start + i], $"{name}.conv{i + 1}", $"{name}.norm{i + 1}", $"{name}.prelu{i + 1}");
        }

        string e = "dense_encoder.", first = phase ? "dense_conv_1" : "conv_1", last = phase ? "dense_conv_2" : "conv_2";
        Conv(network.Encoder[0], $"{e}{first}.0", $"{e}{first}.1", $"{e}{first}.2");
        Dense(network.Encoder, 1, e + (phase ? "dense_block" : "dilated_dense"));
        Conv(network.Encoder[5], $"{e}{last}.0", $"{e}{last}.1", $"{e}{last}.2");
        IReadOnlyList<EnhancementConvLayer<double>> m = network.MaskDecoder, s = network.SecondDecoder;
        Dense(m, 0, "mask_decoder.dense_block");

        if (phase)
        {
            Conv(m[4], "mask_decoder.mask_conv.0.conv", "mask_decoder.mask_conv.1", "mask_decoder.mask_conv.2");
            Conv(m[5], "mask_decoder.mask_conv.3");
            Set(network.Slope, "mask_decoder.lsigmoid.slope");
            Dense(s, 0, "phase_decoder.dense_block");
            Conv(s[4], "phase_decoder.phase_conv.0.conv", "phase_decoder.phase_conv.1", "phase_decoder.phase_conv.2");
            // One convolution here, two in torch: the real part and the imaginary part.
            int each = s[5].Kernel.Length / 2;
            of("phase_decoder.phase_conv_r.weight", each, false).Concat(of("phase_decoder.phase_conv_i.weight", each, false)).ToArray().AsSpan().CopyTo(s[5].Kernel.AsWritableSpan());
            of("phase_decoder.phase_conv_r.bias", 1, true).Concat(of("phase_decoder.phase_conv_i.bias", 1, true)).ToArray().AsSpan().CopyTo(s[5].Bias.AsWritableSpan());
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(s[5].Kernel);
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(s[5].Bias);
            for (int i = 0; i < network.Transformers.Count; i++)
            {
                var block = network.Transformers[i];
                string name = $"TSTransformer.{i / 2}.{(i % 2 == 0 ? "time" : "freq")}_transformer.";
                for (int k = 0; k < 3; k++) Norm(block.Norms[k], $"{name}norm{k + 1}");
                Linear(block.QueryKeyValue, name + "attention.in_proj", '_');
                Linear(block.AttentionOut, name + "attention.out_proj");
                Linear(block.Out, name + "ffn.linear");
                for (int k = 0; k < 8; k++)
                    Set(block.Gru[k], $"{name}ffn.gru.{new[] { "weight_ih", "weight_hh", "bias_ih", "bias_hh" }[k % 4]}_l0{(k < 4 ? "" : "_reverse")}");
            }

            return;
        }

        Conv(m[4], "mask_decoder.sub_pixel.conv");
        Conv(m[5], "mask_decoder.conv_1", "mask_decoder.norm", "mask_decoder.prelu");
        Conv(m[6], "mask_decoder.final_conv");
        Set(network.Slope, "mask_decoder.prelu_out.weight");
        Dense(s, 0, "complex_decoder.dense_block");
        Conv(s[4], "complex_decoder.sub_pixel.conv", "complex_decoder.norm", "complex_decoder.prelu");
        Conv(s[5], "complex_decoder.conv");
        for (int i = 0; i < network.Conformers.Count; i++)
        {
            var block = network.Conformers[i];
            string name = $"TSCB_{(i / 2) + 1}.{(i % 2 == 0 ? "time" : "freq")}_conformer.";
            var norms = new[] { "ff1.fn.norm", "attn.norm", "conv.net.0", "ff2.fn.norm", "post_norm" };
            for (int k = 0; k < 5; k++) Norm(block.Norms[k], name + norms[k]);
            var linears = new[]
            {
                "ff1.fn.fn.net.0", "ff1.fn.fn.net.3", "attn.fn.to_q", "attn.fn.to_kv", "attn.fn.to_out", "conv.net.2", "conv.net.7", "ff2.fn.fn.net.0", "ff2.fn.fn.net.3",
            };
            for (int k = 0; k < 9; k++) Linear(block.Linears[k], name + linears[k]);
            Set(block.Positions, name + "attn.fn.rel_pos_emb.weight");
            int wide = block.BatchNorm.GetRunningMean().Length;
            block.Depthwise.SetParameters(new Vector<double>(of(name + "conv.net.4.conv.weight", block.Depthwise.GetParameters().Length - wide, false)
                .Concat(of(name + "conv.net.4.conv.bias", wide, true)).ToArray()));
            block.BatchNorm.SetParameters(new Vector<double>(new[] { "weight", "bias", "running_mean", "running_var" }
                .SelectMany(p => of($"{name}conv.net.5.{p}", wide, true)).ToArray()));
        }
    }

    internal static void AssertMatches(double[] expected, Tensor<double> output)
    {
        Assert.Equal(new[] { 2, 2, 33, 8 }, output.Shape.ToArray());
        var values = output.ToArray();
        for (int k = 0; k < expected.Length; k++) Assert.InRange(values[k * 101] - expected[k], -1e-6, 1e-6);
    }

    /// <summary>The tensors that training must move, down to every layer's own.</summary>
    internal static double[][] Snapshot(SpectrumEnhancerNetworkLayer<double> network)
        => network.Encoder.Concat(network.MaskDecoder).Concat(network.SecondDecoder)
            .SelectMany(c => c.Norm is null ? new[] { c.Kernel.ToArray(), c.Bias.ToArray() }
                : new[] { c.Kernel.ToArray(), c.Bias.ToArray(), c.Slope.ToArray(), c.Norm.GetParameters().ToArray() })
            .Concat(network.Conformers.SelectMany(b => b.WeightedLayers().Select(l => l.GetParameters().ToArray()).Append(b.Positions.ToArray())))
            .Concat(network.Transformers.SelectMany(b => b.WeightedLayers().Select(l => l.GetParameters().ToArray()).Concat(b.Gru.Select(g => g.ToArray()))))
            .Append(network.Slope.ToArray()).ToArray();

    internal static Tensor<double> Target()
    {
        var target = new Tensor<double>(new[] { 2, 2, 33, 8 });
        for (int i = 0; i < target.Length; i++) target[i / 528, i / 264 % 2, i / 8 % 33, i % 8] = 0.5 + (0.4 * Math.Sin(0.37 * i));
        return target;
    }

    internal static void AssertEveryTensorTrains(AudioNeuralNetworkBase<double> model)
    {
        var before = Snapshot(Network(model));
        for (int i = 0; i < 3; i++) model.Train(BandSplitRNNReference.Mixture(2), Target());
        var after = Snapshot(Network(model));
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }
}

/// <summary>CMGAN (Cao et al. 2022).</summary>
public class CMGANPaperTests
{
    // 33 bins, 8 channels, on Mixture(2): every 101st value of [2, 2, 33, 8].
    private static readonly double[] Expected =
    {
        -0.17046299205547455, 0.09335646163945806, -0.03188620180484232, 0.3904698475701173, -0.13454334661800832, 0.320308825645661,
        0.16251477440882742, -0.1809908389654108, 0.5698044981674761, 0.22658363079650548, 0.27144201788212535,
    };

    private static CMGAN<double> Loaded(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new CMGANOptions { FftSize = 64, HopLength = 16, ConformerDim = 8, DropoutRate = 0 }, changes);
        var model = new CMGAN<double>(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
        model.Predict(BandSplitRNNReference.Mixture(2));   // sizes the lazy layers
        SpectrumEnhancerReference.Load(SpectrumEnhancerReference.Network(model), SpectrumEnhancerReference.Weight);
        return model;
    }

    [Fact]
    public void Spectrograms_MatchTheReference()
    {
        using var model = Loaded();
        SpectrumEnhancerReference.AssertMatches(Expected, model.Predict(BandSplitRNNReference.Mixture(2)));
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        var loss = new CMGANLoss<double>(64, 16, 0.3);
        Assert.Equal(0.35981255295941994, loss.ComputeTapeLoss(BandSplitRNNReference.Spectra(0, 2), BandSplitRNNReference.Spectra(1, 2)).ToArray()[0], 9);
    }

    [Fact]
    public void DefaultNetwork_HasTheReferenceSize()
    {
        var o = new CMGANOptions();
        Assert.Equal((201, 64, 4, 31, 0.2), (o.NumFreqBins, o.ConformerDim, o.NumConformerLayers, o.ConformerKernelSize, o.DropoutRate));
        var network = new SpectrumEnhancerNetworkLayer<float>(o.NumFreqBins, o.ConformerDim, o.NumConformerLayers, o.NumAttentionHeads,
            o.ConformerKernelSize, 0, 0, phase: false);
        network.SetTrainingMode(false);
        network.Forward(new Tensor<float>(new[] { 1, 2, 201, 1 }));
        Assert.Equal(1836889 - SpectrumEnhancerSizes.StepCounters, SpectrumEnhancerSizes.Of(network));
    }

    [Fact]
    public void Training_UpdatesEveryTensor()
    {
        using var model = Loaded();
        SpectrumEnhancerReference.AssertEveryTensorTrains(model);
    }

    [Fact]
    public void Gradients_ReachTheInput()
    {
        using var model = Loaded();
        SpectrumEnhancerSizes.AssertDifferentiable(model, SpectrumEnhancerReference.Target());
    }

    [Fact]
    public void TrainingOptions_ChangeTraining()
    {
        double[] Trained(params (string Option, object Value)[] changes)
        {
            using var model = Loaded(changes);
            for (int i = 0; i < 3; i++) model.Train(BandSplitRNNReference.Mixture(2), SpectrumEnhancerReference.Target());
            return model.Predict(BandSplitRNNReference.Mixture(2)).ToArray();
        }

        var expected = Trained();
        Assert.Equal(expected, Trained());
        Assert.NotEqual(expected, Trained(("WeightDecay", 0.5)));
        Assert.NotEqual(expected, Trained(("LearningRate", 1e-2)));
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Enhanced(params (string Option, object Value)[] changes)
        {
            using var model = Loaded(new[] { ("SampleRate", (object)200), ("SegmentSeconds", 1.0) }.Concat(changes).ToArray());
            var clean = model.Enhance(BandSplitRNNReference.Recording(405));
            Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
            return clean.ToArray();
        }

        var expected = Enhanced();
        Assert.NotEqual(expected, Enhanced(("HopLength", 8)));
        Assert.NotEqual(expected, Enhanced(("SegmentSeconds", 1.5)));
        Assert.NotEqual(expected, Enhanced(("SampleRate", 150)));
        Assert.NotEqual(expected, Enhanced(("PowerLawCompressionExponent", 0.5)));
        Assert.NotEqual(expected, Enhanced(("EnhancePhase", false)));
    }

    [Fact]
    public void StrengthPhaseAndNoiseProfile_ChangeTheResult()
    {
        using var model = Loaded();
        SpectrumEnhancerSizes.AssertStrengthAndProfile(model);
    }

    [Fact]
    public void Clone_KeepsSizesThatFollowOtherOptions()
    {
        Assert.Equal(257, new CMGANOptions { FftSize = 512 }.NumFreqBins);
        var copy = Assert.IsType<CMGANOptions>(AiDotNet.Models.CloneEngine.CopyConfiguration(new CMGANOptions { FftSize = 64 }));
        copy.FftSize = 512;
        Assert.Equal(257, copy.NumFreqBins);
    }
}

/// <summary>MP-SENet (Lu et al. 2023).</summary>
public class MPSENetPaperTests
{
    // 33 bins, 8 channels, on the absolute first channel of Mixture(2) as magnitude and the second as phase, one recording at a time.
    private static readonly double[] Expected =
    {
        0.22096131167153785, 0.7855712317343602, 0.3278234201878375, -2.137918780539927, -0.27441008153652674, -2.2087935556474605,
        0.7052582234058242, 0.21021174841122856, 0.4980835134039773, 1.2097168988731186, -0.8607646877612168,
    };

    private static Tensor<double> Input()
    {
        var x = BandSplitRNNReference.Mixture(2);
        for (int i = 0; i < 528; i++) x[i / 264, 0, i / 8 % 33, i % 8] = Math.Abs(x[i / 264, 0, i / 8 % 33, i % 8]);
        return x;
    }

    private static MPSENet<double> Loaded(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new MPSENetOptions { FFTSize = 64, HopLength = 16, HiddenDim = 8 }, changes);
        var model = new MPSENet<double>(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
        model.Predict(Input());   // sizes the lazy layers
        SpectrumEnhancerReference.Load(SpectrumEnhancerReference.Network(model), SpectrumEnhancerReference.Weight);
        return model;
    }

    [Fact]
    public void Spectrograms_MatchTheReference()
    {
        using var model = Loaded();
        SpectrumEnhancerReference.AssertMatches(Expected, model.Predict(Input()));
    }

    [Fact]
    public void Loss_MatchesTheReference()
    {
        Tensor<double> Polar(int s)
        {
            var x = BandSplitRNNReference.Spectra(s, 2);
            for (int i = 0; i < x.Length; i++)
            {
                int b = i / 396, c = i / 198 % 2, k = i / 6 % 33, t = i % 6;
                x[b, c, k, t] = c == 0 ? Math.Abs(x[b, c, k, t]) : 3 * x[b, c, k, t];
            }

            return x;
        }

        Assert.Equal(1.6963572805786709, new MPSENetLoss<double>(64, 16, 0.3).ComputeTapeLoss(Polar(0), Polar(1)).ToArray()[0], 8);
    }

    [Fact]
    public void DefaultNetwork_HasTheReferenceSize()
    {
        var o = new MPSENetOptions();
        Assert.Equal((201, 64, 4, 4, 128), (o.NumFreqBins, o.HiddenDim, o.NumLayers, o.NumAttentionHeads, o.FeedForwardDim));
        var network = new SpectrumEnhancerNetworkLayer<float>(o.NumFreqBins, o.HiddenDim, o.NumLayers, o.NumAttentionHeads, 1, o.FeedForwardDim, 0, phase: true);
        network.Forward(new Tensor<float>(new[] { 1, 2, 201, 1 }));
        Assert.Equal(2263372, SpectrumEnhancerSizes.Of(network));
    }

    [Fact]
    public void Training_UpdatesEveryTensor()
    {
        using var model = Loaded();
        SpectrumEnhancerReference.AssertEveryTensorTrains(model);
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Enhanced(params (string Option, object Value)[] changes)
        {
            using var model = Loaded(new[] { ("SampleRate", (object)200), ("SegmentSeconds", 1.0) }.Concat(changes).ToArray());
            var clean = model.Enhance(BandSplitRNNReference.Recording(405));
            Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
            return clean.ToArray();
        }

        var expected = Enhanced();
        Assert.NotEqual(expected, Enhanced(("HopLength", 8)));
        Assert.NotEqual(expected, Enhanced(("SegmentSeconds", 1.5)));
        Assert.NotEqual(expected, Enhanced(("SampleRate", 150)));
        Assert.NotEqual(expected, Enhanced(("PowerLawCompressionExponent", 0.5)));
    }

    [Fact]
    public void StrengthAndNoiseProfile_ChangeTheResult()
    {
        using var model = Loaded();
        SpectrumEnhancerSizes.AssertStrengthAndProfile(model);
    }

    [Fact]
    public void Gradients_ReachTheInput()
    {
        using var model = Loaded();
        SpectrumEnhancerSizes.AssertDifferentiable(model, Input());
    }

    [Fact]
    public void Sizes_FollowOtherOptionsUntilSet()
    {
        var o = new MPSENetOptions { FFTSize = 512, HiddenDim = 32 };
        Assert.Equal((257, 64), (o.NumFreqBins, o.FeedForwardDim));
        o.FeedForwardDim = 5;
        Assert.Equal(5, o.FeedForwardDim);
    }
}

internal static class SpectrumEnhancerSizes
{
    // The reference counts torch's batch counter in each of the eight batch norms; there is nothing to load it into here.
    internal const long StepCounters = 8;

    internal static long Of(SpectrumEnhancerNetworkLayer<float> network)
        => network.Encoder.Concat(network.MaskDecoder).Concat(network.SecondDecoder)
            .Sum(c => (long)c.Kernel.Length + c.Bias.Length + (c.Norm is null ? 0 : c.Slope.Length + c.Norm.GetParameters().Length))
        + network.Conformers.Sum(b => b.Positions.Length + b.WeightedLayers().Sum(l => (long)l.GetParameters().Length))
        + network.Transformers.Sum(b => b.Gru.Sum(g => (long)g.Length) + b.WeightedLayers().Sum(l => (long)l.GetParameters().Length))
        + network.Slope.Length;

    /// <summary>Chunks come out as the recording up to then would, once, in order, and as late as the model says.</summary>
    internal static void AssertStreams(AiDotNet.Interfaces.IAudioEnhancer<double> model, Tensor<double> recording)
    {
        var all = recording.ToArray();
        for (int round = 0; round < 2; round++)
        {
            int read = 0, written = 0;
            foreach (int size in new[] { 10, 190, 45, all.Length - 245 })
            {
                var chunk = model.ProcessChunk(new Tensor<double>(all.Skip(read).Take(size).ToArray(), new[] { size })).ToArray();
                read += size;
                Assert.Equal(Math.Max(0, read - model.LatencySamples) - written, chunk.Length);
                if (chunk.Length == 0) continue;
                var whole = model.Enhance(new Tensor<double>(all.Take(read).ToArray(), new[] { read })).ToArray();
                for (int t = 0; t < chunk.Length; t++) Assert.Equal(whole[written + t], chunk[t], 9);
                written += chunk.Length;
            }

            Assert.True(written > 0);
            model.ResetState();
        }
    }

    /// <summary>The gradient of the output with respect to the input exists.</summary>
    internal static void AssertDifferentiable(AudioNeuralNetworkBase<double> model, Tensor<double> input)
    {
        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var output = model.PredictWithGradients(input);
        var loss = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.ReduceSum(AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorSquare(output), null);
        var gradient = tape.ComputeGradients(loss, new[] { input })[input];
        Assert.All(gradient.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.Contains(gradient.ToArray(), v => v != 0);
    }

    internal static void AssertStrengthAndProfile<TModel>(TModel model) where TModel : AiDotNet.Interfaces.IAudioEnhancer<double>
    {
        var noisy = BandSplitRNNReference.Recording(405);
        var clean = model.Enhance(noisy).ToArray();
        Assert.All(clean, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));

        AssertStreams(model, noisy);

        model.EnhancementStrength = 0.25;
        var blended = model.Enhance(noisy).ToArray();
        for (int t = 0; t < 405; t += 7) Assert.Equal((0.25 * clean[t]) + (0.75 * noisy[t]), blended[t], 9);

        model.EnhancementStrength = 1;
        Assert.All(model.Enhance(new Tensor<double>(new[] { 405 })).ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        model.EstimateNoiseProfile(new Tensor<double>(new[] { 405 }));
        var silent = model.Enhance(noisy).ToArray();
        for (int t = 0; t < 405; t += 7) Assert.Equal(clean[t], silent[t], 6);
        Assert.NotEqual(clean, model.EnhanceWithReference(noisy, noisy).ToArray());
    }
}

public class StreamingEnhancerTests
{
    // Reads two samples back and one ahead.
    private static Tensor<double> Filtered(Tensor<double> x)
    {
        double At(int i) => i < 0 || i >= x.Length ? 0 : x[i];
        return new Tensor<double>(Enumerable.Range(0, x.Length).Select(i => At(i) + (2 * At(i - 2)) - At(i + 1)).ToArray(), new[] { x.Length });
    }

    [Fact]
    public void Chunks_JoinWithoutABreak()
    {
        var all = Enumerable.Range(0, 60).Select(i => Math.Sin(i * i)).ToArray();
        int longest = 0;
        var stream = new StreamingEnhancer<double>(x => { longest = Math.Max(longest, x.Length); return Filtered(x); }, context: 2, latency: 1);
        var joined = new List<double>();
        for (int at = 0, size = 1; at < all.Length; at += size, size = (size % 5) + 1)
            joined.AddRange(stream.Process(new Tensor<double>(all.Skip(at).Take(size).ToArray(), new[] { Math.Min(size, all.Length - at) })).ToArray());

        Assert.Equal(Filtered(new Tensor<double>(all, new[] { 60 })).ToArray().Take(59), joined);
        // The past does not pile up.
        Assert.True(longest <= 2 + 1 + 5);
    }

    [Fact]
    public void Channels_StayApart()
    {
        // Each channel gets its own factor.
        var stream = new StreamingEnhancer<double>(x =>
        {
            Assert.Equal(2, x.Shape[0]);
            int n = x.Shape[1];
            return new Tensor<double>(x.ToArray().Select((v, i) => v * (i < n ? 2 : 3)).ToArray(), new[] { 2, n });
        }, context: 3, latency: 2);
        double[] left = new double[12], right = new double[12];
        for (int k = 0; k < 3; k++)
        {
            var chunk = new Tensor<double>(new[] { 2, 4 });
            for (int i = 0; i < 4; i++) (chunk[0, i], chunk[1, i]) = ((4 * k) + i + 1, -((4 * k) + i + 1));
            var ready = stream.Process(chunk);
            int at = k == 0 ? 0 : (4 * k) - 2;
            Assert.Equal(new[] { 2, k == 0 ? 2 : 4 }, ready.Shape.ToArray());
            for (int i = 0; i < ready.Shape[1]; i++) (left[at + i], right[at + i]) = (ready[0, i], ready[1, i]);
        }

        for (int i = 0; i < 10; i++) Assert.Equal((2.0 * (i + 1), -3.0 * (i + 1)), (left[i], right[i]));
        Assert.Throws<ArgumentException>(() => stream.Process(new Tensor<double>(new[] { 4 })));
    }

    [Fact]
    public void RefusedChunks_LeaveNoTrace()
    {
        var stream = new StreamingEnhancer<double>(
            x => x.Shape[0] == 2 ? x : throw new ArgumentException("Two channels, please."), context: 3, latency: 2);
        Assert.Throws<ArgumentException>(() => stream.Process(new Tensor<double>(new[] { 1, 5 })));
        var ready = stream.Process(new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 }));
        Assert.Equal(new double[] { 1, 4 }, ready.ToArray());
    }

    [Fact]
    public void FramesFarApart_ReachTheEnd()
    {
        // 425 samples end 41 after a multiple of 48, more than the half frame of 32 that a frame there reads.
        var recording = BandSplitRNNReference.Recording(425);
        var clean = new SpectrumEnhancement<double>(64, 48, int.MaxValue, 1, phase: false, plain: true).Enhance(recording, x => x, null);
        for (int t = 416; t < 425; t++) Assert.InRange(clean[t] - recording[t], -1e-6, 1e-6);
    }

    [Fact]
    public void Attention_InPartsGivesTheSame()
    {
        var x = new Tensor<double>(new[] { 5, 6, 8 });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(0.7 * i);
        var layer = new ShawConformerLayer<double>(8, 2, 3, 0);
        layer.SetTrainingMode(false);
        var whole = layer.Forward(x).ToArray();
        layer.MostScores = 2 * 6 * 6 * 2;
        var parts = layer.Forward(x).ToArray();
        for (int i = 0; i < whole.Length; i++) Assert.Equal(whole[i], parts[i], 12);
    }
}
