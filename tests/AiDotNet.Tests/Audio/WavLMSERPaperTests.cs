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
/// WavLM with SUPERB's emotion head. The expected values come from transformers' WavLMForSequenceClassification (4.46.3, float64) with 16 features, two layers, no dropout and every parameter
/// set to a formula of its name.
/// </summary>
public class WavLMSERPaperTests
{
    private static readonly double[] Expected =
    {
        0.1951015209559881, 0.27201271593580045, 0.6452589801336038, 0.9018733832622232, 0.026486308149369975,
        0.0057940725377963465, 0.04780600324513236, 0.4296316210784983, 0.7298934972294406, 0.1786575544262725,
    };

    internal static WavLMSER<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5),
        BandSplitRNNReference.Changed(new WavLMSEROptions
        {
            HiddenDim = 16, NumLayers = 2, NumAttentionHeads = 4, FeedForwardDim = 20, FeatureEncoderDim = 8, ClassifierHiddenDim = 6, NumClasses = 5, EmotionLabels = new[] { "angry", "happy", "neutral", "sad", "other" },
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

    private static double[][] Snapshot(WavLMSER<double> model)
        => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();

    [Fact]
    public void LegacyWeightNorm_UsesBothLegacyKeys()
    {
        using var model = Create();
        const string prefix = "wavlm.encoder.pos_conv_embed.conv.";
        bool gain = false, direction = false;
        model.LoadTorchWeights((name, shape) =>
        {
            Assert.DoesNotContain("parametrizations", name);
            gain |= name == prefix + "weight_g";
            direction |= name == prefix + "weight_v";
            return Weight(name, shape);
        }, key => key == prefix + "weight_g" || key == prefix + "weight_v");
        Assert.True(gain && direction);
    }

    [Fact]
    public void IncompleteWeightNorm_IsRejectedBeforeReadingParameters()
    {
        using var model = Create();
        Assert.Throws<ArgumentException>(() => model.LoadTorchWeights(
            (_, _) => throw new InvalidOperationException("Unexpected tensor read."), _ => false));
    }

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
            (model.Head.LayerWeights.Weights, 0.22356648093279657),
            (First(model.Head.Projector), 0.8119591008980123),
            (First(model.Head.Output), 0.557487917308468),
            (First(model.Network.EncoderLayers[0].FeedForwardOutput), 0.7695327451026761),
            (model.Network.Convs[0].Weights, 4.330916798969142),
            (model.Network.RelativeEmbedding.Table, 0.09152299464017678),
        };
        using var tape = new GradientTape<double>();
        var loss = model.DefaultLossFunction.ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels());
        Assert.Equal(1.7727073651182539, loss.ToArray()[0], 7);
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());
        for (int i = 0; i < expected.Length; i++)
        {
            double norm = Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g));
            Assert.True(Math.Abs((norm / expected[i].Norm) - 1) < 1e-5, $"gradient {i}: {norm}, expected {expected[i].Norm}");
        }
    }
    [Fact]
    public void Training_DoesNotStepASkippedLayer()
    {
        // Every layer after the first is always skipped. Weight decay alone would move one that is only gated off.
        using var model = Create(("Seed", 3), ("LayerDropRate", 1.0), ("WeightDecay", 0.1));
        double[] Query(int layer) => model.Network.EncoderLayers[layer].Query.GetTrainableParameters()[0].ToArray();
        double[] first = Query(0), second = Query(1);
        for (int i = 0; i < 3; i++) model.Train(Clips(), Labels());
        Assert.NotEqual(first, Query(0));
        Assert.Equal(second, Query(1));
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
        double[] expected = { 1.7727073651182539, 1.5829932954174502, 1.4453042266358271, 1.3298142167937996 };
        using var model = Create(("LearningRate", 1e-3), ("WeightDecay", 0.01));
        model.LoadTorchWeights(Weight);
        for (int i = 0; i < expected.Length; i++)
        {
            double loss = model.DefaultLossFunction.ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels()).ToArray()[0];
            Assert.True(Math.Abs(loss - expected[i]) < 1e-6, $"step {i}: {loss}, expected {expected[i]}");
            model.Train(Clips(), Labels());
        }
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
        using var copy = Assert.IsType<WavLMSER<double>>(model.DeepCopy());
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

        using var three = Create(("NumClasses", 3), ("EmotionLabels", new[] { "angry", "happy", "sad" }));
        Assert.Equal(3, three.Predict(clip).Length);
        Assert.Throws<ArgumentException>(() => Create(("NumClasses", 3)));

        // Half a second is 8,000 samples at 16 kHz and 4,000 at 8 kHz.
        using var slower = Create(("SampleRate", 8000));
        Assert.Equal(new[] { 0.0, 0.5 }, model.RecognizeEmotionTimeSeries(clip, 500, 500).Select(r => r.StartTime).ToArray());
        Assert.Equal(new[] { 0.0, 0.5, 1.0, 1.5 }, slower.RecognizeEmotionTimeSeries(clip, 500, 500).Select(r => r.StartTime).ToArray());
    }
}
