using System;
using System.Linq;
using AiDotNet.Audio.Features;
using AiDotNet.Audio.Speaker;
using AiDotNet.Audio.VoiceActivity;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>TitaNet (Koluguri et al. 2022) against NeMo's <c>titanet-large</c> encoder and speaker decoder.</summary>
public class TitaNetPaperTests
{
    // torch 2.16 (float64, eval): NeMo v1.23's ConvASREncoder and SpeakerDecoder with 6 mels, 8 filters, a 16-filter
    // epilog, 4 attention channels, 3 outputs and a squeeze reduction of 4, every weight set to Weight(name, i) and the
    // input to Feature(b, m, t) as [2, 6, 40].
    private static readonly double[] ExpectedEmbedding =
    {
        1.132251150928228, 0.4793601836463266, 0.24737646063421076,
        1.1324182553134916, 0.4794385728296005, 0.24738542301504246,
    };

    // NeMo's FilterbankFeatures (80 mels, 25 ms symmetric Hann in a 512-point FFT, 10 ms hop, per_feature) of
    // Recording(8000): every 457th value of [80, 51].
    private static readonly double[] ExpectedFeatures =
    {
        5.99344637628427, 1.9075574913694187, 0.40274594252371965,
        0.25776429281392316, -0.23693367229668716, -0.2506758145604566,
        -0.2423726628264557, -0.23212321486332893, -0.22357689838675038,
    };

    private static double Feature(int b, int m, int t)
        => Math.Sin((0.3 * t * (b + 1)) + (0.7 * m)) + (0.2 * Math.Cos(1.3 * t * (m + 1)));

    private static Tensor<double> Features()
    {
        var input = new Tensor<double>(new[] { 2, 6, 40 });
        for (int b = 0; b < 2; b++)
            for (int m = 0; m < 6; m++)
                for (int t = 0; t < 40; t++) input[b, m, t] = Feature(b, m, t);
        return input;
    }

    private static Tensor<double> Recording(int samples) => new(Enumerable.Range(0, samples)
        .Select(i => (0.5 * Math.Sin(0.05 * i)) + (0.2 * Math.Sin((0.31 * i) + 1) * Math.Sin(0.0007 * i))).ToArray(), new[] { samples });

    private static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, count).Select(k =>
        {
            double v = Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97)));
            return name.EndsWith("gamma", StringComparison.Ordinal) ? 1 + (0.2 * v)
                : name.EndsWith("running_mean", StringComparison.Ordinal) ? 0.1 * v
                : name.EndsWith("running_var", StringComparison.Ordinal) ? 0.75 + (0.25 * v)
                : name.EndsWith("beta", StringComparison.Ordinal) ? (0.3 * v) + 0.2
                : 0.3 * v;
        }).ToArray();
    }

    private static TitaNetOptions Small() => new()
    {
        NumMels = 6, EncoderDim = 8, EpilogDim = 16, AttentivePoolingDim = 4, EmbeddingDim = 3, SEReductionRatio = 4,
    };

    private static TitaNet<double> Model(TitaNetOptions options)
        => new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumMels, outputSize: options.EmbeddingDim), options);

    /// <summary>Sets every weight of a model that has already run once, from the name NeMo's module has in the reference.</summary>
    internal static void Load(TitaNet<double> model, Func<string, int, double[]> weight)
    {
        void Set(LayerBase<double> layer, params string[] names)
        {
            if (layer is NormedConv1DLayer<double> conv)
            {
                conv.LoadTorchWeights(weight(names[0], conv.TorchWeightShape.Aggregate((x, y) => x * y)), null, new double[conv.OutputChannels]);
                return;
            }

            int count = layer.GetParameters().Length;
            layer.SetParameters(new Vector<double>(names.SelectMany(n => weight(n, count / names.Length)).ToArray()));
        }

        void Norm(LayerBase<double> layer, string name)
            => Set(layer, $"{name}/gamma", $"{name}/beta", $"{name}/running_mean", $"{name}/running_var");

        void Biased(LayerBase<double> layer, string kernel, string bias, int outputs)
        {
            if (layer is NormedConv1DLayer<double> conv)
            {
                conv.LoadTorchWeights(weight(kernel, conv.TorchWeightShape.Aggregate((x, y) => x * y)), null, weight(bias, outputs));
                return;
            }

            int count = layer.GetParameters().Length;
            layer.SetParameters(new Vector<double>(weight(kernel, count - outputs).Concat(weight(bias, outputs)).ToArray()));
        }

        int blocks = model.Layers.Count - 3;
        for (int i = 0; i < blocks; i++)
        {
            var layers = Assert.IsType<MarbleNetBlockLayer<double>>(model.Layers[i]).WeightedLayers().ToArray();
            int repeat = i == 0 || i == blocks - 1 ? 1 : 3, l = 0;
            for (int r = 0; r < repeat; r++)
            {
                Set(layers[l++], $"b{i}/dw{r}");
                Set(layers[l++], $"b{i}/pw{r}");
                Norm(layers[l++], $"b{i}/bn{r}");
            }

            Set(layers[l++], $"b{i}/se0");
            Set(layers[l++], $"b{i}/se1");
            if (repeat > 1)
            {
                Set(layers[l++], $"b{i}/res");
                Norm(layers[l++], $"b{i}/resbn");
            }

            Assert.Equal(layers.Length, l);
        }

        var pooling = Assert.IsType<TitaNetPoolingLayer<double>>(model.Layers[blocks]).WeightedLayers().ToArray();
        var norm = Assert.IsType<BatchNormalizationLayer<double>>(model.Layers[blocks + 1]);
        int channels = norm.GetParameters().Length / 8, attention = pooling[1].GetParameters().Length / 4;
        Biased(pooling[0], "att/w0", "att/b0", attention);
        Norm(pooling[1], "att/bn");
        Biased(pooling[2], "att/w1", "att/b1", channels);
        Norm(norm, "emb/bn");

        // The projection's weight is [in, out] here and [out, in] in torch.
        var projection = Assert.IsType<DenseLayer<double>>(model.Layers[blocks + 2]);
        int inputs = 2 * channels, size = projection.GetParameters().Length / (inputs + 1);
        var w = weight("emb/weight", inputs * size);
        projection.SetParameters(new Vector<double>(Enumerable.Range(0, inputs * size)
            .Select(k => w[((k % size) * inputs) + (k / size)]).Concat(weight("emb/bias", size)).ToArray()));
    }

    [Fact]
    public void Embedding_MatchesNeMo()
    {
        var model = Model(Small());
        var input = Features();
        model.Predict(input);   // sizes the lazy layers
        Load(model, Weight);

        var embedding = model.Predict(input);

        Assert.Equal(new[] { 2, 3 }, embedding.Shape.ToArray());
        for (int k = 0; k < 6; k++) Assert.Equal(ExpectedEmbedding[k], embedding[k / 3, k % 3], 9);
    }

    [Fact]
    public void Features_MatchNeMo()
    {
        var features = new NeMoLogMelFrontEnd<double>(16000, 512, 400, 160, 80).Extract(AiDotNetEngine.Current, Recording(8000));

        Assert.Equal(new[] { 1, 80, 51 }, features.Shape.ToArray());
        var actual = features.ToArray();
        for (int i = 0; i < ExpectedFeatures.Length; i++)
            Assert.InRange(actual[i * 457] - ExpectedFeatures[i], -1e-6, 1e-6);
    }

    [Fact]
    public void Batches_KeepRecordingsApart()
    {
        var model = Model(Small());
        var one = Recording(8000);
        var batch = new Tensor<double>(new[] { 2, 8000 });
        for (int i = 0; i < 8000; i++) (batch[0, i], batch[1, i]) = (one[i], one[7999 - i] * one[i]);
        var other = new Tensor<double>(Enumerable.Range(0, 8000).Select(i => batch[1, i]).ToArray(), new[] { 8000 });

        var both = model.ExtractEmbedding(batch);

        var expected = model.ExtractEmbedding(one).ToArray().Concat(model.ExtractEmbedding(other).ToArray()).ToArray();
        Assert.Equal(new[] { 2, expected.Length / 2 }, both.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], both.ToArray()[i], 9);
    }

    [Fact]
    public void DefaultModel_HasThePublishedSize()
    {
        // NVIDIA's titanet-large checkpoint: 25,325,040 trainable parameters, 16,681 x 192 of them its training
        // classifier. Counted from the shapes, without building the network.
        var o = new TitaNetOptions();
        long c = o.EncoderDim, e = o.EpilogDim, r = o.SEReductionRatio, a = o.AttentivePoolingDim;
        long Step(long input, long output, int kernel) => (input * kernel) + (input * output) + (2 * output);
        long Squeeze(long width) => 2 * width * (width / r);
        long total = Step(o.NumMels, c, o.ConvKernelSize) + Squeeze(c);
        for (int b = 1; b <= o.NumEncoderBlocks; b++)
            total += (3 * Step(c, c, o.ConvKernelSize + (4 * b))) + Squeeze(c) + (c * c) + (2 * c);
        total += Step(c, e, 1) + Squeeze(e);
        total += (3 * e * a) + a + (2 * a) + (a * e) + e;
        total += (4 * e) + (((2 * e) + 1) * o.EmbeddingDim);
        Assert.Equal(25_325_040 - (16_681 * 192), total);

        // The same count holds for a built network.
        var small = Small();
        var model = Model(small);
        model.Predict(Features());
        int built = Weighted(model).Sum(l => l.GetTrainableParameters().Sum(p => p.Length));
        Assert.Equal(2705, built);
    }

    [Theory]
    [InlineData("S", 256, 1536)]
    [InlineData("M", 512, 3072)]
    [InlineData("L", 1024, 3072)]
    public void Variant_SetsTheWidths(string variant, int encoder, int epilog)
    {
        var options = new TitaNetOptions { Variant = variant };
        Assert.Equal(encoder, options.EncoderDim);
        Assert.Equal(epilog, options.EpilogDim);
        options.EncoderDim = 64;
        Assert.Equal(64, options.EncoderDim);
    }

    private static LayerBase<double>[] Weighted(TitaNet<double> model) => model.Layers.SelectMany(l => l switch
    {
        MarbleNetBlockLayer<double> block => block.WeightedLayers(),
        TitaNetPoolingLayer<double> pooling => pooling.WeightedLayers(),
        _ => new[] { (LayerBase<double>)l },
    }).ToArray();

    [Fact]
    public void Training_UpdatesEveryLayer()
    {
        var options = Small();
        options.DropoutRate = 0;
        var model = Model(options);
        var input = Features();
        var target = new Tensor<double>(new[] { 2, 3 });
        target[0, 0] = 1;
        target[1, 1] = 1;
        model.Predict(input);
        double[][] Snapshot() => Weighted(model).Select(l => l.GetTrainableParameters().SelectMany(p => p.ToArray()).ToArray()).ToArray();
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
            options.DropoutRate = 0;
            var model = Model(options);
            var input = Features();
            model.Predict(input);
            Load(model, Weight);
            for (int i = 0; i < 3; i++) model.Train(input, new Tensor<double>(new[] { 2, 3 }));
            return Weighted(model).SelectMany(l => l.GetTrainableParameters()).SelectMany(p => p.ToArray()).ToArray();
        }

        Assert.NotEqual(Trained(0), Trained(0.5));
        Assert.Equal(Trained(0.5), Trained(0.5));
    }

    [Fact]
    public void AudioOptions_ChangeTheVoicePrint()
    {
        var recording = Recording(8000);
        double[] Print(Action<TitaNetOptions>? change)
        {
            var options = Small();
            change?.Invoke(options);
            var model = Model(options);
            model.Predict(Features());
            Load(model, Weight);
            return model.ExtractEmbedding(recording).ToArray();
        }

        var expected = Print(null);
        Assert.Equal(1.0, expected.Sum(v => v * v), 9);
        Assert.NotEqual(expected, Print(o => o.SampleRate = 8000));
        Assert.NotEqual(expected, Print(o => o.FftSize = 1024));
        Assert.NotEqual(expected, Print(o => o.HopLength = 80));

        var strict = Small();
        strict.DefaultThreshold = 1.5;
        strict.MinDurationSeconds = 2;
        using var verifier = Model(strict);
        using var lenient = Model(Small());
        Assert.False(verifier.Verify(recording, verifier.ExtractEmbedding(recording)).IsAccepted);
        Assert.True(lenient.Verify(recording, lenient.ExtractEmbedding(recording)).IsAccepted);
        Assert.Equal(2.0, verifier.MinimumDurationSeconds);
    }
}
