using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Foundations;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// data2vec 2.0 (Baevski et al. 2023). The expected values come from fairseq's examples/data2vec in torch (float64, its distance cost too) with 16 features, two
/// blocks, fixed masks, no dropout and every parameter set to a formula of its name.
/// </summary>
public class Data2Vec2PaperTests
{
    private const string Audio = "modality_encoders.AUDIO.";

    // Every 23rd value of the encoder's output.
    private static readonly double[] Expected =
    {
        0.9729124483339135, -0.7096386291636851, 0.0037502152987045623, -2.016907645403398, 0.05135000447526156, -1.1071836306963463,
        0.22374355822720898, -0.6877183741229684, 0.5660446590766384, -1.4575474749797275, -0.8401983874060297, 1.0425866640343875,
        -0.6356215645543856, 0.12197006984499985, 0.8567046901463399, 0.8998520536682946,
    };

    private static Data2Vec2<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 16),
        BandSplitRNNReference.Changed(new Data2Vec2Options
        {
            HiddenDim = 16, NumLayers = 2, NumHeads = 4, FeedForwardDim = 20, ConvChannels = new[] { 8, 8 }, ConvKernels = new[] { 10, 3 }, ConvStrides = new[] { 5, 2 },
            NormalizeWaveform = false, MaskSpanLength = 2, MaskedCopies = 2, TopKLayers = 2, DropoutRate = 0, LayerDropRate = 0,
        }, changes));

    private static Tensor<double> Clips(int batch = 2)
    {
        var x = new Tensor<double>(new[] { batch, 128 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 128; t++) x[b, t] = Math.Sin((0.05 * t * (b + 1)) + b) + (0.3 * Math.Cos((0.41 * t) - (0.2 * b)));
        return x;
    }

    private static double[] Weight(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        if (name.EndsWith("alibi_scale")) return BandSplitRNNReference.Weight(name, count, true).Select(v => v - 0.4).ToArray();
        bool gain = name.EndsWith("weight") && (name.Contains("norm") || name.Contains(".2.1.") || name.Contains("project_features.1"));
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    /// <summary>The network and training of <see cref="Create"/>, with their layers in reach.</summary>
    private sealed class Parts
    {
        public List<LayerBase<double>> Layers { get; } = new();
        public Wav2Vec2Network<double> Network { get; }
        public Data2Vec2Pretraining<double> Training { get; }

        public Parts()
        {
            Network = new Wav2Vec2Network<double>(AiDotNetEngine.Current, Layers, new Wav2Vec2Configuration
            {
                ConvDims = new[] { 8, 8 }, ConvKernels = new[] { 10, 3 }, ConvStrides = new[] { 5, 2 }, LayerNormFeatureEncoder = true, HiddenSize = 16, Layers = 2,
                Heads = 4, IntermediateSize = 20, PositionalConvLayers = 5, PositionalConvKernel = 3, PositionalConvGroups = 4, DistanceBias = true, HiddenDropout = 0,
                AttentionDropout = 0, ActivationDropout = 0, LayerDrop = 0, MaskTimeProbability = 0,
            });
            Training = new Data2Vec2Pretraining<double>(AiDotNetEngine.Current, Layers, new Data2Vec2PretrainingConfiguration
            {
                MaskSpan = 2, Copies = 2, TopLayers = 2, Decay = 0.9, FinalDecay = 0.99, DecaySteps = 10, DecoderWidth = 8, DecoderGroups = 4, DecoderKernel = 3,
                DecoderLayers = 2, DecoderDropout = 0, NoiseDeviation = 0,
            }, Network);
            Network.InitializeLikeReference(new Random(1));
            Training.Initialize(new Random(1));
            Data2Vec2<double>.LoadTorchWeights(AiDotNetEngine.Current, Network, Training, Weight, audioEncoderLayers: 0, decoder: true);
        }
    }

    [Fact]
    public void Encoder_MatchesTheReference()
    {
        var parts = new Parts();
        var hidden = parts.Network.Contextualize(parts.Network.LocalFeatures(Clips()), null, training: false, new Random(0));
        Assert.Equal(new[] { 2, 11, 16 }, hidden.Shape.ToArray());
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(hidden.ToArray()[23 * k] - Expected[k], -1e-7, 1e-7);
    }

    [Fact]
    public void LazyTeacher_LeavesTheCallersLayerSeedsAndDeferredSeedIntact()
    {
        var training = new Parts().Training;
        var enclosing = LayerInitializationSeedScope.CaptureScope();
        try
        {
            var caller = new Random(37);
            var expected = new Random(37);
            LayerInitializationSeedScope.ResumeSequence(caller);
            bool applied = false;
            LayerInitializationSeedScope.DeferToModelSeed(() => applied = true);

            training.AfterUpdate();
            Assert.False(applied);
            Assert.Same(caller, LayerInitializationSeedScope.CurrentSequence);
            Assert.Equal(expected.Next(), LayerInitializationSeedScope.NextSeedOrNull());
            Assert.True(applied);

            training.ForgetTeacher();
            training.AfterUpdate();
            Assert.Equal(expected.Next(), LayerInitializationSeedScope.NextSeedOrNull());
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }
    }

    [Fact]
    public void Training_MatchesTheReference()
    {
        var parts = new Parts();
        var network = parts.Network;
        var masks = new bool[4, 11];
        int[][] hidden = { new[] { 1, 2, 3, 7 }, new[] { 4, 5, 6, 0 }, new[] { 0, 1, 2, 8 }, new[] { 5, 6, 7, 8 } };
        for (int r = 0; r < 4; r++) foreach (int t in hidden[r]) masks[r, t] = true;
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (network.ConvLayers[0].Conv.GetTrainableParameters()[0], 5.071684745686014), (network.Projection.GetTrainableParameters()[0], 1.3607179906696796),
            (network.PositionalConvStack[0].ConvParameters.Weight, 0.8667686893173211), (network.DistanceScale!.Weights, 0.032376591078918375),
            (network.EncoderNorm.GetTrainableParameters()[0], 0.38344581700107083), (network.EncoderLayers[1].FeedForwardOutput.GetTrainableParameters()[0], 1.488622249653259),
            (network.EncoderLayers[1].FinalNorm.GetTrainableParameters()[0], 0.494572381303859), (parts.Training.Decoder[0].GetTrainableParameters()[0], 1.1570043365899128),
            (parts.Training.Decoder[1].GetTrainableParameters()[0], 0.8050351123587876), (parts.Training.Projection.GetTrainableParameters()[0], 2.1781622788004924),
        };
        var all = parts.Layers.SelectMany(l => l.GetTrainableParameters()).ToArray();

        double Step(bool update)
        {
            using var tape = new GradientTape<double>();
            var loss = parts.Training.Loss(Clips(), masks, training: true, new Random(0));
            if (!update) return loss.ToArray()[0];
            var gradients = tape.ComputeGradients(loss, sources: all);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs((Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g)) / expected[i].Norm) - 1) < 1e-5, $"gradient {i}");
            foreach (var weight in all)
            {
                var gradient = gradients[weight].ToArray();
                for (int i = 0; i < gradient.Length; i++) weight[i] -= 0.1 * gradient[i];
                AiDotNetEngine.Current.InvalidatePersistentTensor(weight);
            }

            parts.Training.AfterUpdate();
            return loss.ToArray()[0];
        }

        Assert.Equal(3.1211986541748047, Step(update: true), 6);
        // The student after one step of gradient descent, against a teacher that followed it by 9.1 %.
        Assert.Equal(1.8627009391784668, Step(update: false), 6);
    }

    [Fact]
    public void Slopes_AreAlibis()
    {
        Assert.Equal(new[] { 0.25, 0.0625, 0.015625, 0.00390625 }, Wav2Vec2Network<double>.AlibiSlopes(4));
        var twelve = Wav2Vec2Network<double>.AlibiSlopes(12);
        Assert.Equal(12, twelve.Length);
        Assert.Equal(0.5, twelve[0], 12);
        Assert.Equal(Math.Pow(2, -0.5), twelve[8], 12);
        Assert.Equal(Math.Pow(2, -3.5), twelve[11], 12);
    }

    [Fact]
    public void Masks_HideAsManyFramesInEveryRow()
    {
        var training = new Parts().Training;
        var random = new Random(5);
        for (int i = 0; i < 20; i++)
        {
            var masks = training.DrawMasks(3, 40, random);
            var counts = Enumerable.Range(0, 6).Select(r => Enumerable.Range(0, 40).Count(t => masks[r, t])).ToArray();
            Assert.Single(counts.Distinct());
            Assert.InRange(counts[0], 6, 21);
        }
    }

    [Fact]
    public void Defaults_AreThePublishedBaseModel()
    {
        var o = new Data2Vec2Options();
        Assert.Equal((0.5, 5, 8, 8), (o.MaskProbability, o.MaskSpanLength, o.MaskedCopies, o.TopKLayers));
        Assert.Equal((0.999, 0.99999, 75000), (o.EMADecay, o.EMAEndDecay, o.EMADecaySteps));
        Assert.Equal((384, 4, 7), (o.DecoderDim, o.NumDecoderLayers, o.DecoderKernelSize));
        Assert.Equal((7.5e-4, 0.1, 0.05), (o.LearningRate, o.DropoutRate, o.LayerDropRate));
        using var model = new Data2Vec2<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 1, outputSize: 768), o);
        Assert.Equal(new[] { 1, 768 }, model.Predict(new Tensor<float>(new[] { 400 })).Shape.ToArray());
        // The checkpoint's encoder has 93,163,532; the decoder's four convolutions and its projection come on top.
        long decoder = (384 * 48 * 7) + 384 + (3 * ((384 * 24 * 7) + 384)) + (384 * 768) + 768;
        Assert.Equal(93163532 + decoder, model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(t => (long)t.Length)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.1), ("LayerDropRate", 0.05));
        double[][] Weights() => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();
        var before = Weights();

        for (int i = 0; i < 6; i++) model.Train(Clips(batch), Clips(batch));

        var after = Weights();
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void HiddenFrames_ArePredictedBetterWithTraining()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3), ("MaskedCopies", 4), ("EMADecay", 1.0), ("EMAEndDecay", 1.0));
        double Loss() => ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(Clips(), Clips());
        double before = Loss();
        for (int i = 0; i < 40; i++) model.Train(Clips(), Clips());
        Assert.True(Loss() < 0.8 * before, $"{before} -> {Loss()}");
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), Clips());
        var expected = model.Predict(Clips()).ToArray();
        using var copy = Assert.IsType<Data2Vec2<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void Loading_StartsANewTeacher()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), Clips());
        var saved = model.Serialize();
        var expected = model.Predict(Clips()).ToArray();
        for (int i = 0; i < 3; i++) model.Train(Clips(), Clips());
        Assert.Equal(4, model.TeacherUpdates);

        model.Deserialize(saved);

        Assert.Equal(0, model.TeacherUpdates);
        Assert.Equal(expected, model.Predict(Clips()).ToArray());
        // Training reaches the loaded layers.
        model.Train(Clips(), Clips());
        Assert.Equal(1, model.TeacherUpdates);
        Assert.NotEqual(expected, model.Predict(Clips()).ToArray());
    }

    [Fact]
    public void Features_ComeFromTheLayers()
    {
        using var model = Create(("NormalizeWaveform", true));
        var clip = BandSplitRNNReference.Recording(300);
        var last = model.ExtractEmbeddings(clip);
        Assert.Equal(last.ToArray(), model.ExtractLayerFeatures(clip).ToArray());
        var first = model.ExtractLayerFeatures(clip, 0).ToArray();
        var mean = model.ExtractWeightedFeatures(clip).ToArray();
        for (int i = 0; i < mean.Length; i++) Assert.Equal((first[i] + last.ToArray()[i]) / 2, mean[i], 10);
        Assert.Equal(first, model.ExtractWeightedFeatures(clip, new[] { 2.0, 0.0 }).ToArray());

        // Loudness and offset do not matter to a normalized waveform.
        var louder = AiDotNetEngine.Current.TensorAddScalar(AiDotNetEngine.Current.TensorMultiplyScalar(clip, 3.0), 0.2);
        var same = model.ExtractEmbeddings(louder).ToArray();
        for (int i = 0; i < same.Length; i++) Assert.InRange(same[i] - last.ToArray()[i], -2e-3, 2e-3);
    }

    [Fact]
    public void Teacher_WaitsWhenAStepIsSkipped()
    {
        using var model = new Data2Vec2<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 1, outputSize: 16), new Data2Vec2Options
        {
            HiddenDim = 16, NumLayers = 2, NumHeads = 4, FeedForwardDim = 20, ConvChannels = new[] { 8, 8 }, ConvKernels = new[] { 10, 3 }, ConvStrides = new[] { 5, 2 },
            NormalizeWaveform = false, MaskSpanLength = 2, MaskedCopies = 2, TopKLayers = 2, DropoutRate = 0, LayerDropRate = 0, Seed = 3,
        });
        var clips = new Tensor<float>(Clips().ToArray().Select(v => (float)v).ToArray(), new[] { 2, 128 });
        model.Train(clips, clips);
        Assert.Equal(1, model.TeacherUpdates);

        // A scale that no gradient survives.
        model.EnableMixedPrecision(new AiDotNet.MixedPrecision.MixedPrecisionConfig { InitialLossScale = 3e38, MaxLossScale = 3e38 });
        model.Train(clips, clips);
        Assert.Equal(1, model.TeacherUpdates);

        model.DisableMixedPrecision();
        model.Train(clips, clips);
        Assert.Equal(2, model.TeacherUpdates);
    }
}
