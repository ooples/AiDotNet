using System;
using System.Linq;
using AiDotNet.Audio.Speaker;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// WavLM's x-vector model. The expected values come from transformers' WavLMForXVector (4.46.3, float64) with 16 features, two layers, no dropout and every parameter
/// set to a formula of its name.
/// </summary>
public class WavLMSpeakerPaperTests
{
    private static readonly double[] Expected =
    {
        -0.1474324649467553, 0.8557350117964396, 0.6932059364698027, 0.650584727885066, -0.47240581593128306,
        -0.5892841729833999, 1.1393578262096213, 1.112272466424336, 0.8201904873081307, -0.7544325219309866,
    };

    internal static WavLMSpeaker<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5),
        BandSplitRNNReference.Changed(new WavLMSpeakerOptions
        {
            HiddenDim = 16, NumLayers = 2, NumAttentionHeads = 4, FeedForwardDim = 20, FeatureEncoderDim = 8, DelayWidths = new[] { 8, 8, 8, 8, 12 }, EmbeddingDim = 5,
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

    private static double[][] Snapshot(WavLMSpeaker<double> model)
        => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();

    private static TValue Required<TValue>(TValue? value) where TValue : class
        => value ?? throw new System.InvalidOperationException("The value under test is missing.");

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
    }

    [Fact]
    public void Gradients_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (model.Head.LayerWeights.Weights, 0.24429102059675728),
            (First(model.Head.Projector), 1.74508410932311),
            (First(model.Head.Output), 1.069656767436784),
            (First(model.Network.EncoderLayers[0].FeedForwardOutput), 1.0880570564989727),
            (model.Network.Convs[0].Weights, 20.886185131947315),
            (model.Network.RelativeEmbedding.Table, 0.4194925880518598),
            (First(model.Head.DelayLayers[0]), 2.138478651667955),
        };
        using var tape = new GradientTape<double>();
        var loss = new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<double>().ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels());
        Assert.Equal(2.0972412757335257, loss.ToArray()[0], 7);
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
        // microsoft/wavlm-base-plus-sv has 101,112,153, of which 882,688 belong to its training objective.
        using var model = new WavLMSpeaker<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 1, outputSize: 512));
        Assert.Equal(512, model.Predict(new Tensor<float>(new[] { 5200 })).Length);
        Assert.Equal(100229465, model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(t => (long)t.Length)));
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

    private static Tensor<double> Speakers()
    {
        var y = new Tensor<double>(new[] { 2, 3 });
        y[0, 1] = y[1, 2] = 1;
        return y;
    }

    [Fact]
    public void TrainingSteps_MatchPyTorch()
    {
        // WavLMForXVector's own loss before each of three AdamW steps (learning rate 1e-3, weight decay 0.01) and after the last.
        double[] expected = { 13.34096892654616, 11.520009872275745, 10.159337513578922, 10.419786884324115 };
        using var model = Create(("LearningRate", 1e-3), ("WeightDecay", 0.01), ("NumTrainingSpeakers", 3));
        model.LoadTorchWeights(Weight);
        for (int i = 0; i < expected.Length; i++)
        {
            double loss = model.Head.SpeakerLoss(model.ForwardForTraining(Clips()), Speakers()).ToArray()[0];
            Assert.True(Math.Abs(loss - expected[i]) < 1e-6, $"step {i}: {loss}, expected {expected[i]}");
            model.Train(Clips(), Speakers());
        }
    }

    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    public void HeldOutSpeakerLabels_UseTheMarginLossWithoutTrainingRegularization(int speakers)
    {
        using var model = Create(("Seed", 3), ("NumTrainingSpeakers", speakers),
            ("DropoutRate", 0.2), ("LayerDropRate", 1.0), ("MaskTimeProbability", 0.3));
        var input = Clips();
        var target = speakers == 3 ? Speakers() : Labels();
        var expected = model.Head.SpeakerLoss(model.Predict(input), target).ToArray()[0];

        model.SetTrainingMode(true);
        Assert.Equal(expected, model.EvaluateHeldOutLoss(input, target, model.DefaultLossFunction), 9);
        Assert.True(model.IsTrainingMode);
        model.SetTrainingMode(false);
        Assert.Equal(expected, model.EvaluateHeldOutLoss(input, target, model.DefaultLossFunction), 9);
        Assert.False(model.IsTrainingMode);
    }

    [Fact]
    public void HeldOutEmbeddingTargets_StillUseTheEmbeddingLoss()
    {
        using var model = Create(("Seed", 3), ("NumTrainingSpeakers", 3), ("DropoutRate", 0.2));
        var input = Clips();
        var target = Labels();
        var loss = model.DefaultLossFunction;
        var expected = loss.ComputeTapeLoss(model.Predict(input), target).ToArray()[0];
        Assert.Equal(expected, model.EvaluateHeldOutLoss(input, target, loss), 9);
    }

    [Theory]
    [InlineData(0.0, 0.0)]
    [InlineData(1.0, 1.0)]
    [InlineData(0.5, 0.5)]
    [InlineData(-1.0, 2.0)]
    public void SameWidthEmbeddingTargets_UseEmbeddingLossForTrainingAndEvaluation(double first, double second)
    {
        using var model = Create(("Seed", 3), ("NumTrainingSpeakers", 5), ("WeightDecay", 0.0));
        var input = Clips();
        var target = Labels();
        // Leave the first row one-hot. A single invalid row makes this an embedding batch.
        target[1, 0] = first;
        target[1, 4] = second;
        var loss = model.DefaultLossFunction;
        double expected = loss.ComputeTapeLoss(model.Predict(input), target).ToArray()[0];
        Assert.Equal(expected, model.EvaluateHeldOutLoss(input, target, loss), 9);

        var speakerWeights = Required(model.Head.Speakers).Weights.ToArray();
        var embeddingWeights = First(model.Head.Output).ToArray();
        model.Train(input, target);
        Assert.Equal(speakerWeights, Required(model.Head.Speakers).Weights.ToArray());
        Assert.NotEqual(embeddingWeights, First(model.Head.Output).ToArray());
    }

    [Fact]
    public void SpeakerLabels_TrainOneRecordingAndSurviveACopy()
    {
        using var model = Create(("Seed", 3), ("NumTrainingSpeakers", 3));
        var clip = new Tensor<double>(new[] { 6000 });
        var clips = Clips(1);
        for (int t = 0; t < 6000; t++) clip[t] = clips[0, t];
        var speaker = new Tensor<double>(new[] { 3 });
        speaker[1] = 1;
        var before = Required(model.Head.Speakers).Weights.ToArray();
        model.Train(clip, speaker);
        Assert.NotEqual(before, Required(model.Head.Speakers).Weights.ToArray());
        Assert.Contains(First(Required(model.Head.SpeakerMap)).ToArray(), w => w != 0);
        Assert.Equal(new[] { 5 }, model.Predict(clip).Shape.ToArray());
        using var copy = Assert.IsType<WavLMSpeaker<double>>(model.DeepCopy());
        Assert.Equal(Required(model.Head.Speakers).Weights.ToArray(), Required(copy.Head.Speakers).Weights.ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("NumTrainingSpeakers", -1)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        // Only gradients should move these tensors. Keep masking enabled to train the mask embedding.
        using var model = Create(("Seed", 3), ("DropoutRate", 0.1), ("LayerDropRate", 0.1),
            ("MaskTimeProbability", 0.3), ("WeightDecay", 0.0));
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
        using var copy = Assert.IsType<WavLMSpeaker<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void Embeddings_AreNormalizedForComparison()
    {
        using var model = Create(("Seed", 3));
        var clip = BandSplitRNNReference.Recording(6000);
        var embedding = model.ExtractEmbedding(clip).ToArray();
        Assert.Equal(5, embedding.Length);
        Assert.Equal(1, embedding.Sum(v => v * v), 10);
        Assert.Equal(1, model.ComputeScore(clip, model.ExtractEmbedding(clip)), 10);
    }

    [Fact]
    public void NativeConstructor_RejectsCustomLayers()
    {
        var architecture = new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5);
        using var custom = new DenseLayer<double>(5);
        architecture.Layers.Add(custom);
        var error = Assert.Throws<ArgumentException>(() => new WavLMSpeaker<double>(architecture));
        Assert.Contains("custom layers", error.Message);
    }

    [Fact]
    public void NativeWavLm_RequiresNonemptyMonoWaveforms()
    {
        using var speaker = Create();
        using var emotions = WavLMSERPaperTests.Create();
        var clips = Clips(2);
        var mono = new Tensor<double>(clips.ToArray(), new[] { 2, 1, clips.Shape[1] });
        Assert.Equal(speaker.Predict(clips).ToArray(), speaker.Predict(mono).ToArray());
        Assert.Equal(emotions.Predict(clips).ToArray(), emotions.Predict(mono).ToArray());
        var stereo = new Tensor<double>(clips.ToArray(), new[] { 1, 2, clips.Shape[1] });
        Assert.Throws<ArgumentException>(() => speaker.ExtractEmbedding(stereo));
        Assert.Throws<ArgumentException>(() => speaker.Predict(stereo));
        Assert.Throws<ArgumentException>(() => emotions.Predict(stereo));
        foreach (var invalid in new[] { stereo, new Tensor<double>(new[] { 0, 6000 }), new Tensor<double>(new[] { 1, 1, 1, 6000 }) })
        {
            Assert.Throws<ArgumentException>(() => speaker.ForwardForTraining(invalid));
            Assert.Throws<ArgumentException>(() => emotions.ForwardForTraining(invalid));
        }
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.0)]
    [InlineData(1.5)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void InvalidDropout_IsRejectedAtConstructionAndBeforeTraining(double rate)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("DropoutRate", rate)));
        Assert.Throws<ArgumentOutOfRangeException>(() => WavLMSERPaperTests.Create(("DropoutRate", rate)));
        Assert.Throws<ArgumentOutOfRangeException>(() => HuBERTSERPaperTests.Create(("DropoutRate", rate)));
        Assert.Throws<ArgumentOutOfRangeException>(() => Emotion2VecPaperTests.Create(("DropoutRate", rate)));

        using var model = Create();
        Assert.IsType<WavLMSpeakerOptions>(model.GetOptions()).DropoutRate = rate;
        Assert.Throws<ArgumentOutOfRangeException>(() => model.ForwardForTraining(Clips(1)));
    }

    [Fact]
    public void ExtractEmbedding_RequiresASingleClip()
    {
        using var model = Create();
        Assert.Throws<ArgumentException>(() => model.ExtractEmbedding(Clips(2)));
    }

    [Theory]
    [InlineData("LayerDropRate", -0.1)]
    [InlineData("LayerDropRate", 1.5)]
    [InlineData("LayerDropRate", double.NaN)]
    [InlineData("MaskTimeProbability", -0.1)]
    [InlineData("MaskTimeProbability", double.PositiveInfinity)]
    [InlineData("MaskTimeProbability", double.NaN)]
    public void InvalidTrainingProbabilities_AreRejectedBeforeBuildingTheEncoder(string option, double value)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Create((option, value)));
        Assert.Throws<ArgumentOutOfRangeException>(() => WavLMSERPaperTests.Create((option, value)));
        Assert.Throws<ArgumentOutOfRangeException>(() => HuBERTSERPaperTests.Create((option, value)));
    }

    [Fact]
    public void MissingDelayWidths_AreRejectedBeforeBuildingTheEncoder()
    {
        Assert.Throws<ArgumentException>(() => Create(("DelayWidths", Array.Empty<int>())));
        Assert.Throws<ArgumentException>(() => Create(("DelayWidths", global::AiDotNet.Tests.TestNull.Of<int[]>())));
    }

    [Fact]
    public void ShortAudio_IsRefused()
    {
        // The five time-delay layers read 15 frames at once, and a deviation needs two outputs: 16 frames, 5,200 samples.
        using var model = Create(("Seed", 3));
        Assert.Equal(5, model.Predict(new Tensor<double>(new[] { 5200 })).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 5199 })));
    }
}
