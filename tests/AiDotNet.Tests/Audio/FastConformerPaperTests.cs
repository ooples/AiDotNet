using System;
using System.Linq;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>Rekesh et al. 2023's Fast Conformer with a CTC layer.</summary>
public class FastConformerPaperTests
{
    private static FastConformerOptions Tiny(params (string Option, object Value)[] changes) => BandSplitRNNReference.Changed(new FastConformerOptions
    {
        EncoderDim = 16, NumLayers = 1, NumHeads = 2, FeedForwardDim = 24, ConvKernelSize = 3, NumMels = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, Seed = 5,
    }, changes);

    private static FastConformer<double> Create(params (string Option, object Value)[] changes) => new(RelativeConformerChecks.Architecture(), Tiny(changes));

    [Fact]
    public void Defaults_AreTheLargeModel()
    {
        var o = new FastConformerOptions();
        Assert.Equal((17, 512, 8, 2048, 9, 8, 80, 0.1), (o.NumLayers, o.EncoderDim, o.NumHeads, o.FeedForwardDim, o.ConvKernelSize, o.DownsampleFactor, o.NumMels, o.DropoutRate));
        var c = o.ToConfiguration();
        Assert.Equal((256, ConformerAsrSubsampling.DepthwiseStriding8x, true, true), (c.SubsamplingChannels, c.Subsampling, c.RelativePositions, c.ScaleInput));
        using var model = Create();
        // 51 10 ms frames through three stride-2 convolutions with padding 1: 26, 13, 7 frames of 80 ms.
        Assert.Equal(new[] { 7, 8 }, model.Predict(RelativeConformerChecks.Voice()).Shape.ToArray());
        using var four = Create(("DownsampleFactor", 4));
        Assert.Equal(new[] { 13, 8 }, four.Predict(RelativeConformerChecks.Voice()).Shape.ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("DownsampleFactor", 6)));
    }

    [Fact]
    public void RelativePositions_SurviveSavingCloningAndBatching()
    {
        using var model = Create();
        RelativeConformerChecks.Check(model, model.Network, () => Create());
    }

    [Fact]
    public void Training_LowersTheCtcLoss_AndReachesEveryWeight()
    {
        using var model = new FastConformer<double>(RelativeConformerChecks.Architecture(), Tiny(("DropoutRate", 0.0)),
            new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 2e-3, WeightDecay = 0 }));
        var network = model.Network!;
        var audio = RelativeConformerChecks.Voice();
        double Loss() => network.CtcTrainingLoss(network.FeatureTensor(audio), new[] { 3, 5, 2 }, training: false).ToArray()[0];
        double before = Loss();
        var block = Assert.IsType<RelativeConformerLayer<double>>(Assert.Single(network.Blocks));
        // The key bias shifts all scores of a query alike and batch normalization removes the depthwise bias: neither has a gradient.
        var tensors = block.Attention.Linears.Select(l => l.GetTrainableParameters()[0]).Concat(block.Linears.SelectMany(l => l.GetTrainableParameters()))
            .Append(block.Attention.ContentBias).Append(block.Attention.PositionBias).Append(block.Depthwise.GetTrainableParameters()[0])
            .Concat(block.BatchNorm.GetTrainableParameters()).Concat(network.InputProjection!.GetTrainableParameters()).ToArray();
        var initial = tensors.Select(t => t.ToArray()).ToArray();
        for (int i = 0; i < 40; i++) model.Train(audio, RelativeConformerChecks.Labels(3, 5, 2));
        Assert.True(Loss() < 0.5 * before, $"{Loss()} against {before}");
        for (int i = 0; i < tensors.Length; i++) Assert.False(initial[i].SequenceEqual(tensors[i].ToArray()), $"tensor {i} did not train");
    }

    [Theory]
    [InlineData("EncoderDim", 32)]
    [InlineData("NumLayers", 2)]
    [InlineData("NumHeads", 4)]
    [InlineData("FeedForwardDim", 32)]
    [InlineData("ConvKernelSize", 5)]
    [InlineData("NumMels", 24)]
    [InlineData("SampleRate", 8000)]
    [InlineData("VocabSize", 9)]
    [InlineData("DownsampleFactor", 4)]
    [InlineData("Seed", 6)]
    public void Option_ChangesTheAnswer(string option, object value)
    {
        using var model = Create();
        using var changed = Create((option, value));
        Assert.NotEqual(model.Predict(RelativeConformerChecks.Voice()).ToArray(), changed.Predict(RelativeConformerChecks.Voice()).ToArray());
    }

    [Theory]
    [InlineData("DropoutRate", 0.4)]
    [InlineData("LearningRate", 0.5)]
    [InlineData("FrequencyMasks", 2)]
    [InlineData("TimeMasks", 10)]
    public void TrainingOption_ChangesWhatIsLearned(string option, object value)
    {
        double[] Trained(params (string, object)[] changes)
        {
            using var model = Create(changes);
            for (int i = 0; i < 3; i++) model.Train(RelativeConformerChecks.Voice(), RelativeConformerChecks.Labels(3, 5, 2));
            return model.Predict(RelativeConformerChecks.Voice()).ToArray();
        }

        // Without dropout training repeats exactly, so a difference is the option's.
        var off = ("DropoutRate", (object)0.0);
        Assert.Equal(Trained(off), Trained(off));
        Assert.NotEqual(Trained(off), Trained(off, (option, value)));
    }

    /// <summary>As many labels as the vocabulary has symbols are not one frame of scores, whatever the batch size.</summary>
    [Fact]
    public void Labels_StayLabels_WhenThereAreAsManyAsSymbols()
    {
        using var model = Create(("DownsampleFactor", 4));
        var audio = RelativeConformerChecks.Voice().ToArray();
        double[] labels = [1, 2, 3, 4, 5, 6, 7, 1];
        Tensor<double> Rows(double[] row, int rows) => new(new[] { rows, row.Length }, new Vector<double>(Enumerable.Repeat(row, rows).SelectMany(v => v).ToArray()));
        double Loss(Tensor<double> input, Tensor<double> target) => ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(input, target);
        double expected = model.Network!.CtcTrainingLoss(model.Network.FeatureTensor(RelativeConformerChecks.Voice()), labels.Select(l => (int)l).ToArray(), training: false).ToArray()[0];
        Assert.InRange(expected, 0.1, 1e3);
        Assert.Equal(expected, Loss(RelativeConformerChecks.Voice(), new Tensor<double>(new[] { 8 }, new Vector<double>(labels))), 9);
        Assert.Equal(expected, Loss(Rows(audio, 1), Rows(labels, 1)), 9);
        Assert.Equal(expected, Loss(Rows(audio, 2), Rows(labels, 2)), 9);
        // Scores per frame stay scores: frames that name 1, blank and 2 are the labels 1 and 2.
        var frames = new double[24];
        frames[1] = frames[8] = frames[18] = 1;
        double two = Loss(RelativeConformerChecks.Voice(), new Tensor<double>(new[] { 2 }, new Vector<double>(new double[] { 1, 2 })));
        Assert.Equal(two, Loss(RelativeConformerChecks.Voice(), new Tensor<double>(new[] { 3, 8 }, new Vector<double>(frames))), 9);
        Assert.Equal(two, Loss(Rows(audio, 1), new Tensor<double>(new[] { 1, 3, 8 }, new Vector<double>(frames))), 9);
    }

    /// <summary>A layer of the caller's own can give infinite scores. The winners then share the probability.</summary>
    [Theory]
    [InlineData(new[] { 0.0, double.PositiveInfinity, 3.0 }, 1.0)]
    [InlineData(new[] { 0.0, double.PositiveInfinity, double.PositiveInfinity }, 0.5)]
    [InlineData(new[] { double.NegativeInfinity, 4.0, double.NegativeInfinity }, 1.0)]
    [InlineData(new[] { 0.0, 1.0, 0.0 }, 0.57611688476)]
    public void Confidence_IsFinite_ForInfiniteScores(double[] scores, double expected)
    {
        var (tokens, confidence) = AiDotNet.SpeechRecognition.CtcGreedyDecoding.Decode(new Tensor<double>(new[] { 1, 3 }, new Vector<double>(scores)), 5);
        Assert.Equal(1, Assert.Single(tokens));
        Assert.Equal(expected, confidence, 8);
        Assert.Equal(expected, AiDotNet.SpeechRecognition.CtcGreedyDecoding.Decode(new Tensor<float>(new[] { 1, 3 }, new Vector<float>(scores.Select(s => (float)s).ToArray())), 5).confidence, 6);
    }

    [Fact]
    public void Transcription_ReportsTheCtcProbabilities_AndStreams()
    {
        using var model = Create(("Vocabulary", new[] { "<blank>", "a", "b", "c", "d", "e", "f", "g" }), ("Language", "de"));
        var audio = RelativeConformerChecks.Voice();
        var (tokens, confidence) = AiDotNet.SpeechRecognition.CtcGreedyDecoding.Decode(model.Predict(audio), int.MaxValue);
        var result = model.Transcribe(audio);
        Assert.Equal(confidence, result.Confidence, 12);
        Assert.Equal(string.Concat(tokens.Select(t => "?abcdefg"[t])), result.Text);
        Assert.Equal("de", result.Language);
        Assert.Throws<NotSupportedException>(() => model.Transcribe(audio, includeTimestamps: true));

        using var session = model.StartStreamingSession();
        session.FeedAudio(audio);
        Assert.Equal(result.Text, session.Finalize().Text);
    }
}
