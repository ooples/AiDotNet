using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Classification;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// HTS-AT (Chen et al. 2022). The expected values come from the authors' code, github.com/RetroCirce/HTS-Audio-Transformer, in torch
/// (float64) with 16 mel bands, two stages, 3 events and every parameter set to a formula of its name.
/// </summary>
public class HTSATPaperTests
{
    private static readonly double[] ClipProbabilities =
    {
        0.5128185161318377, 0.6633081263069946, 0.9352973048330895, 0.5794185477893413, 0.6406916248281542, 0.9457773463910851,
    };

    // Every 7th value of [2, 32, 3].
    private static readonly double[] StepProbabilities =
    {
        0.6513994299426992, 0.6546364145237551, 0.9413631952828739, 0.33438985075553657, 0.6407614911318272, 0.7646008607979436, 0.5472267153943541,
        0.7193485206175743, 0.9635617122048822, 0.30943427940745344, 0.7125155933158233, 0.8435795032592704, 0.3916741203406867, 0.6242944374417114,
        0.992041871499525, 0.3996978201308548, 0.6202009941338081, 0.9633999160001147, 0.6228027779950005, 0.6201194947562612, 0.9222013254578454,
        0.6809358960042202, 0.4633928670676835, 0.9016511716499105, 0.28262185121533984, 0.6581248928235862, 0.9801575856677931, 0.48828374968454535,
    };

    internal static HTSAT<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new HTSATOptions
        {
            NumMels = 16, EmbeddingDim = 8, NumLayersPerStage = new[] { 2, 2 }, NumHeadsPerStage = new[] { 2, 4 }, WindowSize = 4, DropPathRate = 0,
            TimeMaskWidth = 0, FrequencyMaskWidth = 0, CustomLabels = new[] { "bell", "dog", "speech" }, SampleRate = 1000, FMin = 0, FMax = 500,
            FftSize = 64, HopLength = 8, DetectionWindowSize = 2,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumMels, outputSize: 3), options);
    }

    private static Tensor<double> Clips(int batch = 2, int frames = 200)
    {
        var x = new Tensor<double>(new[] { batch, frames, 16 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < frames; t++)
                for (int k = 0; k < 16; k++)
                    x[b, t, k] = (1.5 * Math.Sin((0.07 * t * (b + 1)) + (0.41 * k)) * Math.Cos(0.013 * k * t)) + (0.1 * k);
        return x;
    }

    /// <summary>The mask of the shifted windows is kept between predictions and must still be that mask the second time.</summary>
    [Fact]
    public void Predict_AgainGivesTheSameAnswer()
    {
        using var model = Create(("Seed", 4));
        var clips = Clips();
        var first = model.Predict(clips).ToArray();
        Assert.Equal(first, model.Predict(clips).ToArray());
        Assert.Equal(first, model.Predict(clips).ToArray());
    }

    private static Tensor<double> Labels(int batch = 2) => new(new[] { 1.0, 0, 1, 0, 1, 0 }.Take(3 * batch).ToArray(), new[] { batch, 3 });

    private static double[] Weight(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        // Of torch's one-dimensional weights, all belong to normalizations.
        bool gain = name.EndsWith("running_var") || (name.EndsWith(".weight") && shape.Length == 1);
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    /// <summary>Sets every weight from a function that gives a torch tensor by name and shape.</summary>
    internal static void Load(HTSAT<double> model, Func<string, int[], double[]> of)
    {
        var loader = new TorchStateDictLoader<double>(of, AiDotNetEngine.Current);
        int stage = 0, block = 0;
        foreach (var layer in model.Layers)
        {
            switch (layer)
            {
                case BatchNormalizationLayer<double> norm: loader.BatchNorm(norm, "bn0"); break;
                case SwinPatchEmbeddingLayer<double> embed:
                    loader.Conv2d(embed.Projection, "patch_embed.proj");
                    loader.LayerNorm(embed.Norm, "patch_embed.norm");
                    break;
                case SwinTransformerBlockLayer<double> swin:
                    var parts = swin.ReferenceModules;
                    string at = $"layers.{stage}.blocks.{block++}.";
                    loader.LayerNorm(parts.Norm1, at + "norm1");
                    loader.Linear(parts.Qkv, at + "attn.qkv");
                    loader.Linear(parts.Projection, at + "attn.proj");
                    loader.Tensor(parts.RelativePositionBiasTable, at + "attn.relative_position_bias_table");
                    loader.LayerNorm(parts.Norm2, at + "norm2");
                    loader.Linear(parts.Fc1, at + "mlp.fc1");
                    loader.Linear(parts.Fc2, at + "mlp.fc2");
                    break;
                case SwinPatchMergingLayer<double> merge:
                    loader.LayerNorm(merge.Norm, $"layers.{stage}.downsample.norm");
                    loader.Linear(merge.Reduction, $"layers.{stage++}.downsample.reduction");
                    block = 0;
                    break;
                case LayerNormalizationLayer<double> norm: loader.LayerNorm(norm, "norm"); break;
                case TokenSemanticLayer<double> semantic:
                    loader.Tensor(semantic.Kernel, "tscam_conv.weight");
                    loader.Tensor(semantic.Bias, "tscam_conv.bias");
                    break;
            }
        }
    }

    private static double[][] Snapshot(HTSAT<double> model)
        => model.Layers.OfType<LayerBase<double>>().SelectMany(l => l.GetTrainableParameters()).Select(t => t.ToArray()).ToArray();

    [Fact]
    public void Probabilities_MatchTheReference()
    {
        using var model = Create();
        model.Predict(Clips());
        Load(model, Weight);

        var clip = model.Predict(Clips());
        var steps = model.StepProbabilities(Clips());

        Assert.Equal(new[] { 2, 3 }, clip.Shape.ToArray());
        Assert.Equal(new[] { 2, 32, 3 }, steps.Shape.ToArray());
        for (int k = 0; k < ClipProbabilities.Length; k++) Assert.InRange(clip.ToArray()[k] - ClipProbabilities[k], -1e-7, 1e-7);
        for (int k = 0; k < StepProbabilities.Length; k++) Assert.InRange(steps.ToArray()[k * 7] - StepProbabilities[k], -1e-7, 1e-7);
    }

    [Fact]
    public void Training_MatchesTheReference()
    {
        using var model = Create();
        model.Predict(Clips());
        Load(model, Weight);
        model.SetTrainingMode(true);
        var swin = model.Layers.OfType<SwinTransformerBlockLayer<double>>().ToArray();
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (model.Layers.OfType<BatchNormalizationLayer<double>>().Single().GetTrainableParameters()[0], 0.07619512967823962),
            (model.Layers.OfType<SwinPatchEmbeddingLayer<double>>().Single().Projection.GetTrainableParameters()[0], 0.37190917156667824),
            (swin[1].ReferenceModules.RelativePositionBiasTable, 0.012125585364850842),
            (model.Layers.OfType<SwinPatchMergingLayer<double>>().Single().Reduction.GetTrainableParameters()[0], 0.5625701843989952),
            (swin[3].ReferenceModules.Fc1.GetTrainableParameters()[0], 0.39237151966232386),
            (model.Layers.OfType<LayerNormalizationLayer<double>>().Single().GetTrainableParameters()[0], 0.18450083435825668),
            (model.Layers.OfType<TokenSemanticLayer<double>>().Single().Kernel, 1.2347972078172156),
        };

        using var tape = new GradientTape<double>();
        var loss = new SmoothedEventLoss<double>().ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels());
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());

        Assert.Equal(0.8670214937808606, loss.ToArray()[0], 7);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs((Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g)) / expected[i].Norm) - 1) < 1e-5, $"gradient {i}");
    }

    [Fact]
    public void Defaults_ArePublished()
    {
        var o = new HTSATOptions();
        Assert.Equal((32000, 1024, 320, 64, 50, 14000), (o.SampleRate, o.FftSize, o.HopLength, o.NumMels, o.FMin, o.FMax));
        Assert.Equal((96, 8, 4, 4, 0.1, 0.0), (o.EmbeddingDim, o.WindowSize, o.PatchSize, o.NumSemanticGroups, o.DropPathRate, o.LabelSmoothing));
        Assert.Equal(new[] { 2, 2, 6, 2 }, o.NumLayersPerStage);
        Assert.Equal(new[] { 4, 8, 16, 32 }, o.NumHeadsPerStage);
        Assert.Equal((64, 8), (o.TimeMaskWidth, o.FrequencyMaskWidth));

        // The order that models trained on AudioSet score its classes in.
        Assert.Equal(527, HTSAT<double>.AudioSetLabels.Distinct().Count());
        Assert.Equal(new[] { "Speech", "Dog", "Music", "Silence", "Field recording" }, new[] { 0, 74, 137, 500, 526 }.Select(i => HTSAT<double>.AudioSetLabels[i]));
    }

    [Fact]
    public void WindowsLongerThanTheImage_AreCut()
    {
        // 256 frames of 8 samples at 1 kHz.
        using var model = Create(("DetectionWindowSize", 10.0), ("WindowOverlap", 0.0));
        Assert.Equal(2.04, model.TimeResolution, 12);
        Assert.Equal(new[] { 2, 3 }, model.GetEventProbabilities(BandSplitRNNReference.Recording(4080)).Shape.ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        using var model = Create(("Seed", 3), ("DropPathRate", 0.1), ("DropoutRate", 0.1), ("TimeMaskWidth", 8), ("FrequencyMaskWidth", 2), ("LearningRate", 1e-3));
        model.Predict(Clips(batch));
        var before = Snapshot(model);

        for (int i = 0; i < 4; i++) model.Train(Clips(batch), Labels(batch));

        var after = Snapshot(model);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Labels_AreLearned(bool semantic)
    {
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3), ("UseTokenSemanticModule", semantic));
        for (int i = 0; i < 40; i++) model.Train(Clips(), Labels());
        var present = model.Predict(Clips()).ToArray();
        for (int k = 0; k < present.Length; k++) Assert.Equal(Labels().ToArray()[k] > 0.5, present[k] > 0.5);
    }

    [Fact]
    public void ShortSpectrograms_AreRepeated()
    {
        using var model = Create(("Seed", 3));
        var once = Clips(1, 60);
        // 256 frames fit in the image, so 60 fit four times.
        var values = once.ToArray();
        var four = new Tensor<double>(Enumerable.Range(0, 4).SelectMany(_ => values).ToArray(), new[] { 1, 240, 16 });
        Assert.Equal(model.Predict(four).ToArray(), model.Predict(once).ToArray());
        Assert.Equal(new[] { 3 }, model.Predict(once.Reshape(60, 16)).Shape.ToArray());
        Assert.Equal(model.Predict(once).ToArray(), model.Predict(once.Reshape(1, 1, 60, 16)).ToArray());
    }

    [Fact]
    public void ImagesThatDoNotFold_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => Create(("NumLayersPerStage", new[] { 1, 1, 1, 1 }), ("NumHeadsPerStage", new[] { 1, 1, 1, 1 })));   // 2 rows for 4 groups
        Assert.Throws<ArgumentException>(() => Create(("NumHeadsPerStage", new[] { 2 })));
        Assert.Throws<ArgumentException>(() => Create(("FeedForwardRatio", 2.5)));
    }

    [Fact]
    public void Detect_GivesEachEventItsOwnTime()
    {
        // A tone from 0.8 to 1.4 s of 2 s.
        double[] Audio(double tone) => Enumerable.Range(0, 2000).Select(n => (n is >= 800 and < 1400 ? tone * Math.Sin(2 * Math.PI * 0.2 * n) : 0) + (0.01 * Math.Sin(1.7 * n * n))).ToArray();
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3), ("Threshold", 0.5), ("WindowOverlap", 0.0));
        var with = model.Features(new Tensor<double>(Audio(1), new[] { 2000 }));
        var without = model.Features(new Tensor<double>(Audio(0), new[] { 2000 }));
        var both = new Tensor<double>(with.ToArray().Concat(without.ToArray()).ToArray(), new[] { 2, with.Shape[0], 16 });
        var labels = new Tensor<double>(new[] { 0.0, 1, 0, 0, 0, 0 }, new[] { 2, 3 });
        for (int i = 0; i < 60; i++) model.Train(both, labels);

        var found = model.Detect(new Tensor<double>(Audio(1), new[] { 2000 })).Events;

        Assert.NotEmpty(found);
        Assert.All(found, e => Assert.Equal("dog", e.EventType));
        Assert.All(found, e => Assert.InRange(e.PeakTime, e.StartTime, e.EndTime));
        Assert.InRange(found.Max(e => e.EndTime), 0, 2);
        Assert.Empty(model.Detect(new Tensor<double>(Audio(0), new[] { 2000 })).Events);
        Assert.Equal(new[] { 1, 3 }, model.GetEventProbabilities(new Tensor<double>(Audio(1), new[] { 2000 })).Shape.ToArray());
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), Labels());
        var expected = model.Predict(Clips()).ToArray();
        using var copy = Assert.IsType<HTSAT<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void LabelSmoothing_MovesTheLabels()
    {
        var scores = new Tensor<double>(new[] { 0.3, -1.2, 2 }, new[] { 1, 3 });
        var smoothed = new Tensor<double>(new[] { 0.9, 0.1, 0.9 }, new[] { 1, 3 });
        double expected = new SmoothedEventLoss<double>().ComputeTapeLoss(scores, smoothed).ToArray()[0];
        Assert.Equal(expected, new SmoothedEventLoss<double>(0.2).ComputeTapeLoss(scores, Labels(1)).ToArray()[0], 12);
        Assert.Equal(expected, new SmoothedEventLoss<double>(0.2).CalculateLoss(scores.ToVector(), Labels(1).ToVector()), 12);
    }
}
