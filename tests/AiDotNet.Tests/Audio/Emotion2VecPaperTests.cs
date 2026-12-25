using System;
using System.Linq;
using AiDotNet.Audio.Emotion;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// emotion2vec (Ma et al. 2023). The expected values come from FunASR's implementation in torch (float64) with 16 features, two blocks, three
/// tokens, no dropout and every parameter set to a formula of its name.
/// </summary>
public class Emotion2VecPaperTests
{
    private static readonly double[] Logits =
    {
        0.45894339249844673, 0.45124879073348906, 0.3675407408547128, 1.3725327181148101, -0.30435621071490926,
        2.1260528059774253, -0.18318618471766152, 0.8216319676996477, 2.0713814764534906, -1.1619437443672453,
    };

    internal static Emotion2Vec<double> Create(params (string Option, object Value)[] changes) => Create(null, changes);

    private static Emotion2Vec<double> Create(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer, params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5),
        BandSplitRNNReference.Changed(SmallOptions(), changes), optimizer);

    private static Emotion2VecOptions SmallOptions() => new()
    {
        TransformerDim = 16, NumTransformerLayers = 2, NumAttentionHeads = 4, FeedForwardDim = 20, NumUtteranceTokens = 3, NumClasses = 5,
        EmotionLabels = new[] { "angry", "happy", "neutral", "sad", "other" }, ConvChannels = new[] { 8, 8 }, ConvKernels = new[] { 10, 3 },
        ConvStrides = new[] { 5, 2 }, NormalizeWaveform = false, DropoutRate = 0, LayerDropRate = 0, PositionalKernelSize = 3, PositionalGroups = 4,
    };

    private sealed class GradientProbe : Emotion2Vec<double>
    {
        public GradientProbe() : base(new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5), SmallOptions()) { }

        public Tensor<double> Clip(Tensor<double> gradient) => ClipGradient(gradient);
    }

    [Fact]
    public void TrainingOptimizer_UsesUnclippedPaperDefaultsAndPreservesCallerClipping()
    {
        using var model = Create((nameof(Emotion2VecOptions.LearningRate), 0.0002));
        var actual = ((IOwnTrainingSetup<double>)model).ResolveTrainingOptimizer();
        Assert.Same(model.TrainingOptimizer, actual);
        var settings = Assert.IsType<AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(actual.GetOptions());
        Assert.Equal(0.0002, settings.InitialLearningRate);
        Assert.False(settings.EnableGradientClipping);
        Assert.Equal(0.0, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(actual, model.MaxGradNormValue));

        var supplied = new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            { EnableGradientClipping = true });
        using var custom = Create(supplied);
        Assert.Same(supplied, ((IOwnTrainingSetup<double>)custom).ResolveTrainingOptimizer());
        Assert.True(NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(supplied, custom.MaxGradNormValue) > 0.0);
    }

    [Fact]
    public void DisabledClipping_PreservesGradientsAndRespectsPositiveOverrides()
    {
        using var model = new GradientProbe();
        var gradient = new Tensor<double>(new[] { 3.0, 4.0 }, new[] { 2 });
        Assert.Same(gradient, model.Clip(gradient));
        using (model.ScopeMaxGradNormOverride(-1))
            Assert.Same(gradient, model.Clip(gradient));
        using (model.ScopeMaxGradNormOverride(2.5))
            Assert.Equal(new[] { 1.5, 2.0 }, model.Clip(gradient).ToArray());
    }

    private static Tensor<double> Clips(int batch = 2)
    {
        var x = new Tensor<double>(new[] { batch, 128 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 128; t++) x[b, t] = Math.Sin((0.05 * t * (b + 1)) + b) + (0.3 * Math.Cos((0.41 * t) - (0.2 * b)));
        return x;
    }

    private static Tensor<double> Labels(int batch = 2)
    {
        var y = new Tensor<double>(new[] { batch, 5 });
        y[0, 1] = 1;
        if (batch > 1) y[1, 4] = 1;
        return y;
    }

    private static double[] Weight(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        if (name.EndsWith("alibi_scale")) return BandSplitRNNReference.Weight(name, count, true).Select(v => v - 0.4).ToArray();
        bool gain = name.EndsWith("weight") && (name.Contains("norm") || name.Contains(".2.1.") || name.Contains("project_features.1"));
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    private static double[][] Snapshot(Emotion2Vec<double> model)
        => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();

    [Theory]
    [InlineData(-0.01)]
    [InlineData(1.01)]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity)]
    public void LayerDrop_RejectsInvalidProbabilities(double probability)
    {
        var options = new Emotion2VecOptions { LayerDropRate = probability };
        Assert.Throws<ArgumentOutOfRangeException>(() => options.ToConfiguration());
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("LayerDropRate", probability)));
    }

    [Fact]
    public void InvalidConvolutionOrTokenCounts_AreRejectedAtConstruction()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("ConvStrides", new[] { 5, 0 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("NumUtteranceTokens", -1)));
        foreach (string option in new[] { "ConvChannels", "ConvKernels", "ConvStrides" })
            Assert.Throws<ArgumentNullException>(() => Create((option, global::AiDotNet.Tests.TestNull.Of<int[]>())));
        using var withoutTokens = Create(("NumUtteranceTokens", 0));
        Assert.Null(withoutTokens.Network.LeadingTokens);
    }

    [Fact]
    public void Logits_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight, audioEncoderLayers: 1);
        var y = model.Predict(Clips());
        Assert.Equal(new[] { 2, 5 }, y.Shape.ToArray());
        for (int k = 0; k < Logits.Length; k++) Assert.InRange(y.ToArray()[k] - Logits[k], -1e-7, 1e-7);
    }

    [Fact]
    public void LoadingAnotherCheckpoint_ReplacesTheCachedPrediction()
    {
        using var warmed = Create();
        using var fresh = Create();
        var input = Clips();
        warmed.LoadTorchWeights(Weight, audioEncoderLayers: 1);
        var before = warmed.Predict(input).ToArray();
        double[] Changed(string key, int[] shape)
        {
            var values = Weight(key, shape);
            if (key == "proj.bias") values[0] += 1.0;
            return values;
        }
        warmed.LoadTorchWeights(Changed, audioEncoderLayers: 1);
        fresh.LoadTorchWeights(Changed, audioEncoderLayers: 1);
        var after = warmed.Predict(input).ToArray();
        Assert.NotEqual(before, after);
        Assert.Equal(fresh.Predict(input).ToArray(), after);
    }

    [Fact]
    public void Gradients_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight, audioEncoderLayers: 1);
        var network = model.Network;
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (network.LeadingTokens!.Weights, 0.7654963918343552), (network.DistanceScale!.Weights, 0.022859682732699914),
            (network.ConvLayers[0].Conv.GetTrainableParameters()[0], 6.770561287555262), (network.EncoderLayers[0].Output.GetTrainableParameters()[0], 1.3147626111839112),
            (network.EncoderLayers[0].FeedForwardOutput.GetTrainableParameters()[0], 1.9962893461274311),
            (network.EncoderLayers[1].FeedForwardOutput.GetTrainableParameters()[0], 2.7209711055847787),
            (((LayerBase<double>)model.Layers[^1]).GetTrainableParameters()[0], 3.021612315023713),
        };
        using var tape = new GradientTape<double>();
        var loss = model.DefaultLossFunction.ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels());
        Assert.Equal(2.960518860971791, loss.ToArray()[0], 7);
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs((Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g)) / expected[i].Norm) - 1) < 1e-5, $"gradient {i}");
    }

    [Fact]
    public void HeldOutLoss_UsesUnregularizedLogits()
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.2), ("LayerDropRate", 0.5));
        model.LoadTorchWeights(Weight, audioEncoderLayers: 1);
        var input = Clips();
        double expected = model.DefaultLossFunction.ComputeTapeLoss(model.Predict(input), Labels()).ToArray()[0];
        Assert.Equal(expected, model.EvaluateHeldOutLoss(input, Labels(), model.DefaultLossFunction), 8);
    }

    [Fact]
    public void TrainingSteps_MatchPyTorch()
    {
        // The loss before each of three AdamW steps (learning rate 1e-3, weight decay 0.01) and after the last one.
        double[] expected = { 2.960518860971791, 2.543712468727093, 2.1822636544152108, 1.8850742527180242 };
        // The recipe's warmup and cosine decay are left out, so an optimizer with a fixed rate is given.
        using var model = Create(new AiDotNet.Optimizers.AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            { InitialLearningRate = 1e-3, WeightDecay = 0.01, EnableGradientClipping = false }));
        model.LoadTorchWeights(Weight, audioEncoderLayers: 1);
        for (int i = 0; i < expected.Length; i++)
        {
            double loss = model.DefaultLossFunction.ComputeTapeLoss(model.Predict(Clips()), Labels()).ToArray()[0];
            Assert.True(Math.Abs(loss - expected[i]) < 1e-6, $"step {i}: {loss}, expected {expected[i]}");
            model.Train(Clips(), Labels());
        }
    }

    [Fact]
    public void Defaults_AreThePublishedBaseModel()
    {
        var o = new Emotion2VecOptions();
        Assert.Equal((768, 12, 12, 3072, 10), (o.TransformerDim, o.NumTransformerLayers, o.NumAttentionHeads, o.FeedForwardDim, o.NumUtteranceTokens));
        Assert.Equal((7.5e-5, 0.01, 0.1, 0.05), (o.LearningRate, o.WeightDecay, o.DropoutRate, o.LayerDropRate));
        o.NumClasses = 9;
        using var model = new Emotion2Vec<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 1, outputSize: 9), o);
        Assert.Equal(new[] { 9 }, model.Predict(new Tensor<float>(new[] { 400 })).Shape.ToArray());
        // The checkpoint of emotion2vec+ base has 93,178,133.
        Assert.Equal(93178133, model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(t => (long)t.Length)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.1), ("LayerDropRate", 0.05));
        var before = Snapshot(model);
        for (int i = 0; i < 6; i++) model.Train(Clips(batch), Labels(batch));
        var after = Snapshot(model);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void Emotions_AreLearned()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3));
        for (int i = 0; i < 40; i++) model.Train(Clips(), Labels());
        var y = model.Predict(Clips()).ToArray();
        Assert.Equal(1, Array.IndexOf(y, y.Take(5).Max()));
        Assert.Equal(9, Array.IndexOf(y, y.Skip(5).Max()));
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), Labels());
        var expected = model.Predict(Clips()).ToArray();
        using var copy = Assert.IsType<Emotion2Vec<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void Recognition_UsesTheWaveform()
    {
        using var model = Create(("NormalizeWaveform", true));
        var clip = BandSplitRNNReference.Recording(300);
        var probabilities = model.GetEmotionProbabilities(clip);
        Assert.Equal(new[] { "angry", "happy", "neutral", "sad", "other" }, probabilities.Keys.ToArray());
        Assert.Equal(1, probabilities.Values.Sum(), 10);
        Assert.Equal(probabilities.OrderByDescending(p => p.Value).First().Key, model.RecognizeEmotion(clip).Emotion);
        // The utterance's embedding, not its emotion scores.
        Assert.Equal(16, model.ExtractEmotionFeatures(clip).Length);
    }

    [Fact]
    public void RecognitionOptions_ChangeTheResult()
    {
        var clip = BandSplitRNNReference.Recording(16000);
        using var model = Create();
        using var without = Create(("IncludeArousalValence", false));
        Assert.NotEqual(0, model.RecognizeEmotion(clip).Arousal);
        Assert.Equal(0, without.RecognizeEmotion(clip).Arousal);
        Assert.Equal(0, without.RecognizeEmotion(clip).Valence);

        // Half a second is 8,000 samples at 16 kHz and 4,000 at 8 kHz.
        using var slower = Create(("SampleRate", 8000));
        Assert.Equal(new[] { 0.0, 0.5 }, model.RecognizeEmotionTimeSeries(clip, 500, 500).Select(r => r.StartTime).ToArray());
        Assert.Equal(new[] { 0.0, 0.5, 1.0, 1.5 }, slower.RecognizeEmotionTimeSeries(clip, 500, 500).Select(r => r.StartTime).ToArray());
    }
}
