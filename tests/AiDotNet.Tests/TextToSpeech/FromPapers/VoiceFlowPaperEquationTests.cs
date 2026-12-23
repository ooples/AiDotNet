using System;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>
/// VoiceFlow against the statements and equations of its paper (Guo et al. 2023, arXiv:2309.05027). Nothing here comes from
/// the authors' program.
/// </summary>
public class VoiceFlowPaperEquationTests
{
    private const int Mel = 8;

    private static VoiceFlowOptions Small() => new()
    {
        HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, FeedForwardChannels = 32, PrenetDropout = 0.0, DropoutRate = 0.0,
        DurationPredictorChannels = 16, EstimatorChannels = 8, MelChannels = Mel, SegmentFrames = 12, SamplingSteps = 3,
        VocabSize = 5, TextSymbols = new[] { "a", "b", "c", "d", "e" }, RectificationSamplingSteps = 4,
    };

    private static VoiceFlow<double> Create(VoiceFlowOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: Mel) { RandomSeed = 11 }, options);

    private static TtsTrainingSample<double> Sample(int? speaker = null)
    {
        int[] durations = { 3, 5, 2, 4 };
        var mel = new Tensor<double>(new[] { durations.Sum(), Mel });
        for (int f = 0; f < mel.Shape[0]; f++)
            for (int c = 0; c < Mel; c++) mel[f, c] = Math.Sin(0.4 * f + 0.3 * c);
        return new TtsTrainingSample<double>
        {
            Tokens = new Tensor<double>(new[] { 0.0, 1.0, 2.0, 3.0 }, new[] { 4 }), Mel = mel, Durations = durations, SpeakerId = speaker,
        };
    }

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new VoiceFlowOptions();
        Assert.Equal(16000, o.SampleRate);
        Assert.Equal(0.0125 * 16000, o.HopSize);
        Assert.Equal(0.050 * 16000, o.WindowSize);
        Assert.Equal(80, o.MelChannels);
        Assert.Equal(1e-4, o.LearningRate);
        Assert.Equal(2.0, o.SegmentFrames * o.HopSize / (double)o.SampleRate);
        o.Validate();
    }

    [Fact]
    public void Solver_FollowsEquation6()
    {
        // x_{(k+1)/N} = x_{k/N} + u(x_{k/N}, y, k/N) / N, written out by hand with the estimator's own values.
        var options = Small();
        var network = new VoiceFlowNetwork<double>(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, options);
        const int frames = 8, steps = 3;
        var noise = new Tensor<double>(new[] { frames, Mel });
        var condition = new Tensor<double>(new[] { frames, Mel });
        for (int f = 0; f < frames; f++)
            for (int c = 0; c < Mel; c++)
            {
                noise[f, c] = Math.Cos(1.7 * f + 0.9 * c);
                condition[f, c] = Math.Sin(0.3 * f - 0.8 * c);
            }
        var mask = Tensor<double>.CreateDefault(new[] { 1, 1, 1, frames }, 1.0);

        var expected = noise.ToArray();
        for (int k = 0; k < steps; k++)
        {
            var field = network.Field(new Tensor<double>(expected.ToArray(), new[] { frames, Mel }), condition, k / 3.0, mask).ToArray();
            for (int i = 0; i < expected.Length; i++) expected[i] += field[i] / steps;
        }

        var actual = network.Solve(noise, condition, steps, mask).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
        Assert.NotEqual(noise.ToArray(), actual);
    }

    [Fact]
    public void Synthesis_IsRepeatable_AndDependsOnTheStepCount()
    {
        var options = Small();
        options.SamplingSteps = 2;
        var model = Create(options);
        var coarse = model.Synthesize("a b c").ToArray();
        Assert.Equal(coarse, model.Synthesize("a b c").ToArray());
        options.SamplingSteps = 6;
        Assert.NotEqual(coarse, model.Synthesize("a b c").ToArray());
    }

    [Fact]
    public void Training_LowersTheObjective()
    {
        var options = Small();
        options.LearningRate = 2e-3;
        var model = Create(options);
        var sample = Sample();
        double before = model.EvaluateTrainingObjective(sample);
        for (int i = 0; i < 60; i++) model.Train(sample);
        Assert.True(model.EvaluateTrainingObjective(sample) < before);
    }

    [Fact]
    public void Rectification_StartsAfterTheGivenStep_AndSurvivesSaving()
    {
        var options = Small();
        options.RectificationStartStep = 2;
        var model = Create(options);
        var sample = Sample();
        model.Train(sample);
        model.Train(sample);
        Assert.False(model.IsRectifying);
        model.Train(sample);
        Assert.True(model.IsRectifying);
        double expected = model.EvaluateTrainingObjective(sample);

        var restored = Create(new VoiceFlowOptions(options));
        restored.Deserialize(model.Serialize());
        Assert.True(restored.IsRectifying);
        Assert.Equal(expected, restored.EvaluateTrainingObjective(sample));
    }

    [Fact]
    public void Speakers_ChangeTheOutput_AndAreRequired()
    {
        var options = Small();
        options.NumSpeakers = 3;
        var model = Create(options);
        Assert.Throws<InvalidOperationException>(() => model.Synthesize("a b"));
        model.Train(Sample(speaker: 1));
        model.Voice = new TtsVoice<double> { SpeakerId = 0 };
        var first = model.Synthesize("a b").ToArray();
        model.Voice = new TtsVoice<double> { SpeakerId = 2 };
        Assert.NotEqual(first, model.Synthesize("a b").ToArray());
    }

    [Fact]
    public void Text_NeedsKnownPhones()
    {
        var model = Create(Small());
        Assert.Equal(new[] { 1.0, 4.0 }, model.TextToTokens("b e").ToArray());
        Assert.Throws<ArgumentException>(() => model.TextToTokens("b hello"));
        var options = Small();
        options.TextPhonemizer = text => string.Join(" ", text.ToCharArray());
        Assert.Equal(new[] { 1.0, 4.0 }, Create(options).TextToTokens("be").ToArray());
        options = Small();
        options.TextSymbols = null;
        Assert.Throws<InvalidOperationException>(() => Create(options).TextToTokens("a"));
    }

    [Fact]
    public void Training_WithoutDurations_IsRefused()
    {
        var model = Create(Small());
        var sample = Sample();
        Assert.ThrowsAny<Exception>(() => model.Train(new TtsTrainingSample<double> { Tokens = sample.Tokens, Mel = sample.Mel }));
        Assert.ThrowsAny<Exception>(() => model.Train(sample.Tokens, sample.Mel ?? throw new InvalidDataException()));
    }
}
