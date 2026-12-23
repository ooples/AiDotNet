using System;
using System.Linq;
using AiDotNet.Audio.VoiceActivity;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>MarbleNet (Jia et al. 2021) against NeMo's <c>marblenet_3x2x64</c> encoder and decoder.</summary>
public class MarbleNetPaperTests
{
    // torch 2.16 (float64, eval): NeMo v1.23's ConvASREncoder and ConvASRDecoderClassification with 6 features, widths
    // 8 and 4, every weight set to Weight(name, i) and the input to Feature(b, m, t) as [2, 6, 40].
    private static readonly double[] Expected =
        { 0.08139595518190862, -0.011738143709736568, 0.08142789861035021, -0.0116301816351915 };

    private static double Feature(int b, int m, int t)
        => Math.Sin((0.3 * t * (b + 1)) + (0.7 * m)) + (0.2 * Math.Cos(1.3 * t * (m + 1)));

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

    private static MarbleNet<double> Model(MarbleNetOptions options)
        => new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumMels, outputSize: 2), options);

    [Fact]
    public void Logits_MatchNeMo()
    {
        var model = Model(new MarbleNetOptions { NumMels = 6, InitialFilters = 8 });
        var input = new Tensor<double>(new[] { 2, 6, 40 });
        for (int b = 0; b < 2; b++)
            for (int m = 0; m < 6; m++)
                for (int t = 0; t < 40; t++) input[b, m, t] = Feature(b, m, t);
        model.Predict(input);   // sizes the lazy classifier

        for (int i = 0; i < 6; i++)
        {
            var layers = Assert.IsType<MarbleNetBlockLayer<double>>(model.Layers[i]).WeightedLayers().ToArray();
            bool separable = i < 5;
            int perStep = separable ? 3 : 2, repeat = i is >= 1 and <= 3 ? 2 : 1;
            for (int l = 0; l < layers.Length; l++)
            {
                bool shortcut = l >= repeat * perStep;
                int step = l / perStep, part = shortcut ? l - (repeat * perStep) + 1 : (l % perStep) + (separable ? 0 : 1);
                int count = layers[l].GetParameters().Length;
                if (part == 2)
                {
                    string name = shortcut ? $"b{i}/resbn" : $"b{i}/bn{step}";
                    int channels = count / 4;
                    layers[l].SetParameters(new Vector<double>(new[] { "gamma", "beta", "running_mean", "running_var" }
                        .SelectMany(p => Weight($"{name}/{p}", channels)).ToArray()));
                }
                else
                {
                    layers[l].SetParameters(new Vector<double>(Weight(
                        shortcut ? $"b{i}/res" : $"b{i}/{(part == 0 ? "dw" : "pw")}{step}", count)));
                }
            }
        }

        // The classifier's weight is [in, out] here and [out, in] in torch.
        var weight = Weight("dec/weight", 16);
        model.Layers[6].SetParameters(new Vector<double>(Enumerable.Range(0, 16).Select(k => weight[((k % 2) * 8) + (k / 2)])
            .Concat(Weight("dec/bias", 2)).ToArray()));

        var logits = model.Predict(input);

        Assert.Equal(new[] { 2, 2 }, logits.Shape.ToArray());
        for (int k = 0; k < 4; k++) Assert.Equal(Expected[k], logits[k / 2, k % 2], 9);
    }

    [Fact]
    public void DefaultModel_HasThePublishedSize()
    {
        // MarbleNet-3x2x64: 89,154 trainable parameters (the paper's 88K).
        var model = Model(new MarbleNetOptions());
        model.Predict(new Tensor<double>(new[] { 1, 64, 63 }));
        Assert.Equal(89_154, Weighted(model).Sum(l => l.GetTrainableParameters().Sum(p => p.Length)));
    }

    private static LayerBase<double>[] Weighted(MarbleNet<double> model) => model.Layers
        .SelectMany(l => l is MarbleNetBlockLayer<double> block ? block.WeightedLayers() : new[] { (LayerBase<double>)l }).ToArray();

    [Fact]
    public void Training_UpdatesEveryLayer()
    {
        var model = Model(new MarbleNetOptions { NumMels = 6, InitialFilters = 8, DropoutRate = 0 });
        var input = new Tensor<double>(new[] { 2, 6, 40 });
        for (int b = 0; b < 2; b++)
            for (int m = 0; m < 6; m++)
                for (int t = 0; t < 40; t++) input[b, m, t] = Feature(b, m, t);
        var target = new Tensor<double>(new[] { 2, 2 });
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
    public void Probabilities_ComeFromTheSegmentAroundEachFrame()
    {
        var model = Model(new MarbleNetOptions { InitialFilters = 8 });
        var audio = new Tensor<double>(new[] { 16000 });
        for (int i = 0; i < audio.Length; i++) audio[i] = Math.Sin(0.05 * i) * (i > 8000 ? 1 : 0.01);
        int frame = model.FrameSize, segment = (int)(0.63 * 16000), k = 15;

        var probabilities = model.GetFrameProbabilities(audio);

        Assert.Equal(16000 / frame, probabilities.Length);
        var around = new Tensor<double>(new[] { segment });
        int start = (k * frame) + (frame / 2) - (segment / 2);
        for (int i = 0; i < segment; i++) around[i] = audio[start + i];
        Assert.Equal(model.GetSpeechProbability(around), probabilities[k], 12);
        Assert.All(probabilities, p => Assert.InRange(p, 0.0, 1.0));
    }

    [Fact]
    public void Features_MatchNeMo()
    {
        // torchaudio.transforms.MFCC as AudioToMFCCPreprocessor sets it up in marblenet_3x2x64.yaml (float64): every 311th value of [1, 64, 51].
        double[] expected =
        {
            -17.726568528630793, 17.792538258184205, -5.739553693039307, -4.572209689391547, 0.13929583012916683, -1.727780054378315,
            -2.5014073264335166, -0.40127080091346345, -0.5702794410709275, -0.007172053268177056, -0.3166748618274804,
        };
        var audio = new Tensor<double>(Enumerable.Range(0, 8000).Select(t => (0.4 * Math.Sin(0.05 * t)) + (0.2 * Math.Sin(0.0003 * t * t))
            + (0.1 * Math.Cos(1.1 * t))).ToArray(), new[] { 8000 });

        var features = new AiDotNet.Audio.Features.TorchMfccFrontEnd<double>(16000, 512, 400, 160, 64, 64)
            .Extract(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, audio);

        Assert.Equal(new[] { 1, 64, 51 }, features.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.InRange(features.ToArray()[i * 311] - expected[i], -1e-6, 1e-6);
    }

    [Fact]
    public void Streaming_KeepsTheLastSegment()
    {
        var model = Model(new MarbleNetOptions { InitialFilters = 8 });
        var audio = new Tensor<double>(new[] { 12800 });
        for (int i = 0; i < audio.Length; i++) audio[i] = Math.Sin(0.03 * i) + (0.3 * Math.Sin(0.21 * i));
        double last = 0;
        for (int c = 0; c < 8; c++)
        {
            var chunk = new Tensor<double>(new[] { 1600 });
            for (int i = 0; i < 1600; i++) chunk[i] = audio[(c * 1600) + i];
            last = model.ProcessChunk(chunk).Probability;
        }

        int segment = (int)(0.63 * 16000);
        var tail = new Tensor<double>(new[] { segment });
        for (int i = 0; i < segment; i++) tail[i] = audio[audio.Length - segment + i];
        Assert.Equal(model.GetSpeechProbability(tail), last, 12);
    }

    [Fact]
    public void ResetState_ForgetsTheStream()
    {
        var model = Model(new MarbleNetOptions { InitialFilters = 8 });
        Tensor<double> Chunk(double pitch)
        {
            var chunk = new Tensor<double>(new[] { 1600 });
            for (int i = 0; i < 1600; i++) chunk[i] = Math.Sin(pitch * i);
            return chunk;
        }

        double fresh = model.ProcessChunk(Chunk(0.03)).Probability;
        model.ProcessChunk(Chunk(0.4));
        Assert.NotEqual(fresh, model.ProcessChunk(Chunk(0.03)).Probability);
        model.ResetState();
        Assert.Equal(fresh, model.ProcessChunk(Chunk(0.03)).Probability);
    }
}
