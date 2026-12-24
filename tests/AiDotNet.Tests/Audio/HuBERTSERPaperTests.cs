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
/// HuBERT with SUPERB's emotion head. The expected values come from transformers' HubertForSequenceClassification (4.46.3, float64) with 16 features, two layers, no dropout and every parameter
/// set to a formula of its name.
/// </summary>
public class HuBERTSERPaperTests
{
    private static readonly double[] Expected =
    {
        -0.35948023811454805, -0.12740347745187672, 0.25765504977082854, 0.6708184936339319, 0.21267753367559827,
        -0.22212717822315606, 0.07620498275745713, 0.42817240298423187, 0.6947728917034908, 0.12061130713334828,
    };

    internal static HuBERTSER<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5),
        BandSplitRNNReference.Changed(new HuBERTSEROptions
        {
            TransformerDim = 16, NumTransformerLayers = 2, NumAttentionHeads = 4, FeedForwardDim = 20, FeatureEncoderDim = 8, ClassifierHiddenDim = 6, NumClasses = 5, EmotionLabels = new[] { "angry", "happy", "neutral", "sad", "other" },
            DropoutRate = 0, LayerDropRate = 0, MaskTimeProbability = 0,
        }, changes));

    private static Tensor<double> Clips(int batch = 2)
    {
        var x = new Tensor<double>(new[] { batch, 6000 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 6000; t++) x[b, t] = Math.Sin((0.05 * t * (b + 1)) + b) + (0.3 * Math.Cos((0.41 * t) - (0.2 * b)));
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
        bool gain = (name.EndsWith("weight") && name.Contains("norm")) || name.EndsWith("gru_rel_pos_const") || name.EndsWith("original0");
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    private static Tensor<double> First(ILayer<double> layer) => ((LayerBase<double>)layer).GetTrainableParameters()[0];

    private static double[][] Snapshot(HuBERTSER<double> model)
        => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();

    [Fact]
    public void Outputs_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        var y = model.ForwardForTraining(Clips());
        Assert.Equal(new[] { 2, 5 }, y.Shape.ToArray());
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(y.ToArray()[k] - Expected[k], -1e-7, 1e-7);

        // The reference scores are logits. Both prediction APIs must apply softmax exactly once.
        var input = Clips();
        var predictions = model.Predict(input);
        string[] labels = { "angry", "happy", "neutral", "sad", "other" };
        for (int row = 0; row < input.Shape[0]; row++)
        {
            var logits = Expected.Skip(row * labels.Length).Take(labels.Length).ToArray();
            double maximum = logits.Max();
            double total = logits.Sum(score => Math.Exp(score - maximum));
            var clip = new Tensor<double>(input.ToArray().Skip(row * input.Shape[1]).Take(input.Shape[1]).ToArray(),
                new[] { input.Shape[1] });
            var probabilities = model.GetEmotionProbabilities(clip);
            for (int i = 0; i < labels.Length; i++)
            {
                double expected = Math.Exp(logits[i] - maximum) / total;
                Assert.InRange(predictions[row, i] - expected, -1e-7, 1e-7);
                Assert.InRange(probabilities[labels[i]] - expected, -1e-7, 1e-7);
            }
        }
    }

    [Fact]
    public void Gradients_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (model.Head.LayerWeights.Weights, 0.2553518166894605),
            (First(model.Head.Projector), 0.7615370122344761),
            (First(model.Head.Output), 0.44672558327366535),
            (First(model.Network.EncoderLayers[0].FeedForwardOutput), 1.0644245326950077),
            (First(model.Network.ConvLayers[0].Conv), 4.754665099785784),
        };
        using var tape = new GradientTape<double>();
        var loss = model.DefaultLossFunction.ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels());
        Assert.Equal(1.8440928778617085, loss.ToArray()[0], 7);
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());
        for (int i = 0; i < expected.Length; i++)
        {
            double norm = Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g));
            Assert.True(Math.Abs((norm / expected[i].Norm) - 1) < 1e-5, $"gradient {i}: {norm}, expected {expected[i].Norm}");
        }
    }

    [Fact]
    public void Defaults_AreThePublishedBaseModel()
    {
        // superb/hubert-base-superb-er has 94,569,617.
        using var model = new HuBERTSER<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 1, outputSize: 4), new HuBERTSEROptions { NumClasses = 4, EmotionLabels = new[] { "neutral", "happy", "angry", "sad" } });
        Assert.Equal(4, model.Predict(new Tensor<float>(new[] { 400 })).Length);
        Assert.Equal(94569617, model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(t => (long)t.Length)));
    }
    [Fact]
    public void HeldOutLoss_UsesUnregularizedLogits()
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.2), ("LayerDropRate", 0.5));
        model.LoadTorchWeights(Weight);
        var input = Clips();
        var probabilities = model.Predict(input);
        double expected = -0.5 * (Math.Log(probabilities[0, 1]) + Math.Log(probabilities[1, 4]));
        Assert.Equal(expected, model.EvaluateHeldOutLoss(input, Labels(), model.DefaultLossFunction), 8);
    }

    [Fact]
    public void TrainingSteps_MatchPyTorch()
    {
        // The loss before each of three AdamW steps (learning rate 1e-3, weight decay 0.01) and after the last one.
        double[] expected = { 1.8440928778617085, 1.6572368281994718, 1.5198233225275364, 1.4078964095184991 };
        using var model = Create(("LearningRate", 1e-3), ("WeightDecay", 0.01));
        model.LoadTorchWeights(Weight);
        for (int i = 0; i < expected.Length; i++)
        {
            double loss = model.DefaultLossFunction.ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels()).ToArray()[0];
            Assert.True(Math.Abs(loss - expected[i]) < 1e-6, $"step {i}: {loss}, expected {expected[i]}");
            model.Train(Clips(), Labels());
        }
    }

    [Fact]
    public void LayerDrop_UsesTheConstructedEncoderAfterOptionsChange()
    {
        using var model = Create(("Seed", 3), ("LayerDropRate", 1.0), ("WeightDecay", 0.1));
        var options = Assert.IsType<HuBERTSEROptions>(model.GetOptions());
        options.LayerDropRate = 0.0;
        Assert.Equal(1.0, model.Network.Configuration.LayerDrop);
        var skipped = First(model.Network.EncoderLayers[1].Query);
        var before = skipped.ToArray();
        var head = First(model.Head.Output).ToArray();
        model.Train(Clips(), Labels());
        Assert.Equal(before, First(model.Network.EncoderLayers[1].Query).ToArray());
        Assert.NotEqual(head, First(model.Head.Output).ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        // Ask SpecAugment to mask part of the clip so its embedding receives gradients.
        using var model = Create(("Seed", 3), ("DropoutRate", 0.1), ("LayerDropRate", 0.1), ("MaskTimeProbability", 0.3));
        var before = Snapshot(model);
        for (int i = 0; i < 8; i++) model.Train(Clips(batch), Labels(batch));
        var after = Snapshot(model);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int k = 0; k < before.Length; k++) Assert.False(before[k].SequenceEqual(after[k]), $"tensor {k} did not train");
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), Labels());
        var expected = model.Predict(Clips()).ToArray();
        using var copy = Assert.IsType<HuBERTSER<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void Recognition_GivesProbabilitiesAndTheUtteranceVector()
    {
        using var model = Create(("Seed", 3));
        var clip = BandSplitRNNReference.Recording(6000);
        var probabilities = model.GetEmotionProbabilities(clip);
        Assert.Equal(new[] { "angry", "happy", "neutral", "sad", "other" }, probabilities.Keys.ToArray());
        Assert.Equal(1, probabilities.Values.Sum(), 10);
        Assert.Equal(probabilities.OrderByDescending(p => p.Value).First().Key, model.RecognizeEmotion(clip).Emotion);
        Assert.Equal(6, model.ExtractEmotionFeatures(clip).Length);
    }

    [Fact]
    public void Emotions_AreLearned()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 1e-2));
        // The scores first settle at one half for each of the two labels; they separate between steps 80 and 160.
        for (int i = 0; i < 250; i++) model.Train(Clips(), Labels());
        var y = model.Predict(Clips()).ToArray();
        Assert.Equal(1, Array.IndexOf(y, y.Take(5).Max()));
        Assert.Equal(9, Array.IndexOf(y, y.Skip(5).Max()));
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
