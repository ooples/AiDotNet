using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.FromPapers;
using YourTTSOptions = AiDotNet.TextToSpeech.FromPapers.YourTTSOptions;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>YourTTS against the statements and equations of its paper (Casanova et al. 2022, arXiv:2112.02418). Nothing here
/// comes from the authors' program.</summary>
public class YourTTSPaperTests
{
    private const int Hop = 64;

    private static YourTTSOptions Small() => new()
    {
        HiddenDim = 8, InterChannels = 8, FilterChannels = 16, NumEncoderLayers = 1, NumFlowSteps = 2, FlowLayers = 1,
        PosteriorLayers = 2, DropoutRate = 0.0, DurationPredictorDropout = 0.0, DurationPredictorFlows = 2,
        UpsampleRates = new[] { 8, 8 }, UpsampleKernelSizes = new[] { 16, 16 }, UpsampleInitialChannels = 16,
        ResblockKernelSizes = new[] { 3 }, ResblockDilationSizes = new[] { new[] { 1, 3 } }, DiscriminatorPeriods = new[] { 2, 3 },
        DiscriminatorWidthDivisor = 16, FftSize = 256, WindowSize = 256, MelChannels = 8, HopSize = Hop, SegmentSize = 1024,
        VocabSize = 6, SpeakerEncoderDim = 8, SpeakerEncoderFilters = new[] { 8, 8, 8, 8 },
    };

    private static AiDotNet.TextToSpeech.FromPapers.YourTTS<double> Create(YourTTSOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1) { RandomSeed = 11 }, options);

    private static Tensor<double> Recording(double pitch, int samples = 40 * Hop)
    {
        var x = new Tensor<double>(new[] { samples });
        for (int i = 0; i < samples; i++) x[i] = 0.4 * Math.Sin(pitch * i) + 0.1 * Math.Sin(2.7 * pitch * i + 1.0);
        return x;
    }

    private static Tensor<double> Tokens() => new(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 4 });

    private static TtsTrainingSample<double> Sample(int? language = 1)
        => new() { Tokens = Tokens(), Audio = Recording(0.11), LanguageId = language };

    private static double Distance(Tensor<double> a, Tensor<double> b)
        => Enumerable.Range(0, Math.Min(a.Length, b.Length)).Sum(i => Math.Abs(a[i] - b[i]));

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new YourTTSOptions();
        o.Validate();
        Assert.Equal(16000, o.SampleRate);
        Assert.Equal(10, o.NumEncoderLayers);
        Assert.Equal(196, o.HiddenDim + o.LanguageEmbeddingDim);
        Assert.Equal(4, o.LanguageEmbeddingDim);
        Assert.Equal(3, o.NumLanguages);
        Assert.Equal(4, o.NumFlowSteps);
        Assert.Equal(4, o.FlowLayers);
        Assert.Equal(16, o.PosteriorLayers);
        Assert.Equal(0.8, o.Beta1);
        Assert.Equal(0.99, o.Beta2);
        Assert.Equal(0.01, o.WeightDecay);
        Assert.Equal(2e-4, o.LearningRate);
        Assert.Equal(0.999875, o.LearningRateDecay);
        Assert.Equal(9.0, o.SpeakerConsistencyLossWeight);
        Assert.False(o.UseSpeakerConsistencyLoss);
        Assert.Equal(512, o.SpeakerEmbeddingDim);
        Assert.Equal(new[] { 32, 64, 128, 256 }, o.SpeakerEncoderFilters);
    }

    [Fact]
    public void Copy_KeepsEverySetting()
    {
        var o = Small();
        o.UseSpeakerConsistencyLoss = true;
        o.SpeakerConsistencyLossWeight = 3;
        var copy = new YourTTSOptions(o);
        Assert.Equal(8, copy.SpeakerEncoderDim);
        Assert.Equal(o.SpeakerEncoderFilters, copy.SpeakerEncoderFilters);
        Assert.NotSame(o.SpeakerEncoderFilters, copy.SpeakerEncoderFilters);
        Assert.True(copy.UseSpeakerConsistencyLoss);
        Assert.Equal(3, copy.SpeakerConsistencyLossWeight);
        Assert.Equal(6, copy.VocabSize);
        Assert.Equal(3, copy.NumLanguages);
    }

    [Fact]
    public void Validate_RejectsWhatCannotWork()
    {
        void Rejects(Action<YourTTSOptions> change)
        {
            var o = Small();
            change(o);
            Assert.Throws<ArgumentException>(() => Create(o));
        }
        Rejects(o => o.NumSpeakers = 5);
        Rejects(o => o.LanguageEmbeddingDim = 3);
        Rejects(o => o.SpeakerEncoderFilters = new[] { 8, 8, 8 });
        Rejects(o => o.SpeakerConsistencyLossWeight = 0);
    }

    [Fact]
    public void Synthesis_NeedsARecordingAndALanguage()
    {
        using var model = Create(Small());
        Assert.ThrowsAny<Exception>(() => model.Predict(Tokens()));
        model.Voice = new TtsVoice<double> { ReferenceAudio = Recording(0.1) };
        Assert.ThrowsAny<Exception>(() => model.Predict(Tokens()));
        model.Voice = new TtsVoice<double> { ReferenceAudio = Recording(0.1), LanguageId = 2 };
        var audio = model.Predict(Tokens());
        Assert.True(audio.Length > 0);
        Assert.Equal(0, audio.Length % Hop);
        Assert.All(audio.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    [Fact]
    public void SpeakerEmbedding_HasLengthOneAndDependsOnTheVoice()
    {
        using var model = Create(Small());
        var a = model.ComputeSpeakerEmbedding(Recording(0.05));
        var b = model.ComputeSpeakerEmbedding(Recording(0.6));
        Assert.Equal(new[] { 8 }, a.Shape.ToArray());
        Assert.Equal(1.0, a.ToArray().Sum(v => v * v), 6);
        Assert.True(Distance(a, b) > 1e-6);
    }

    [Fact]
    public void ConsistencyLoss_IsMinusAlphaTimesTheCosine()
    {
        var options = Small();
        using var model = Create(options);
        double without = model.EvaluateTrainingObjective(Sample());
        options.UseSpeakerConsistencyLoss = true;
        double nine = model.EvaluateTrainingObjective(Sample()) - without;
        options.SpeakerConsistencyLossWeight = 3;
        double three = model.EvaluateTrainingObjective(Sample()) - without;
        Assert.NotEqual(0.0, nine);
        Assert.InRange(nine, -9.000001, 9.000001);
        Assert.Equal(nine / 3, three, 6);
    }

    [Fact]
    public void Training_ChangesTheModelButNotTheSpeakerEncoder()
    {
        var options = Small();
        options.UseSpeakerConsistencyLoss = true;
        options.LearningRate = 2e-3;
        using var model = Create(options);
        var voice = Recording(0.2);
        model.Voice = new TtsVoice<double> { ReferenceAudio = voice, LanguageId = 1 };
        var embedding = model.ComputeSpeakerEmbedding(voice);
        double before = model.EvaluateTrainingObjective(Sample());
        for (int step = 0; step < 20; step++) model.Train(Sample());
        double after = model.EvaluateTrainingObjective(Sample());
        Assert.True(after < before, $"The objective went from {before} to {after}.");
        Assert.Equal(embedding.ToArray(), model.ComputeSpeakerEmbedding(voice).ToArray());
    }

    [Fact]
    public void Training_NeedsTheLanguage()
    {
        using var model = Create(Small());
        Assert.Throws<ArgumentException>(() => model.Train(Sample(language: null)));
    }

    // A state no freshly built model has, so that a test sees whether it was really saved.
    private static void LoadEncoder(AiDotNet.TextToSpeech.FromPapers.YourTTS<double> model)
    {
        var state = new HaspSpeakerEncoder<double>(AiDotNetEngine.Current, 8, new[] { 8, 8, 8, 8 }).State
            .ToDictionary(pair => pair.Key, pair => pair.Value.Clone());
        foreach (var tensor in state.Values)
            for (int i = 0; i < tensor.Length; i++) tensor[i] = tensor[i] * (1.1 + 0.1 * Math.Cos(i));
        model.LoadSpeakerEncoder(state);
    }

    private static void SavedModelSpeaksInTheSameVoice(AiDotNet.TextToSpeech.FromPapers.YourTTS<double> model)
    {
        var voice = new TtsVoice<double> { ReferenceAudio = Recording(0.2), LanguageId = 1 };
        model.Voice = voice;
        using var restored = Create(Small());
        restored.Deserialize(model.Serialize());
        restored.Voice = voice;
        void Same(Tensor<double> expected, Tensor<double> actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            Assert.True(Distance(expected, actual) < 1e-9);
        }
        Same(model.ComputeSpeakerEmbedding(Recording(0.2)), restored.ComputeSpeakerEmbedding(Recording(0.2)));
        Same(model.Predict(Tokens()), restored.Predict(Tokens()));
        Same(model.ConvertVoice(Recording(0.1), Recording(0.2)), restored.ConvertVoice(Recording(0.1), Recording(0.2)));
    }

    [Fact]
    public void TrainedFromScratch_WithItsOwnEncoder_SpeaksTheSameAfterSaving()
    {
        using var model = Create(Small());
        for (int step = 0; step < 3; step++) model.Train(Sample());
        SavedModelSpeaksInTheSameVoice(model);
    }

    [Fact]
    public void LoadedSpeakerEncoder_IsSavedWithTheModel()
    {
        using var model = Create(Small());
        var before = model.ComputeSpeakerEmbedding(Recording(0.2));
        LoadEncoder(model);
        Assert.True(Distance(before, model.ComputeSpeakerEmbedding(Recording(0.2))) > 1e-6);
        model.Train(Sample());
        SavedModelSpeaksInTheSameVoice(model);
    }

    [Fact]
    public void VoiceConversion_KeepsTheTimingAndFollowsTheTarget()
    {
        using var model = Create(Small());
        var source = Recording(0.11, 20 * Hop + 7);
        var toLow = model.ConvertVoice(source, Recording(0.05));
        var toHigh = model.ConvertVoice(source, Recording(0.6));
        Assert.Equal(new[] { 20 * Hop }, toLow.Shape.ToArray());
        Assert.True(Distance(toLow, toHigh) > 1e-9);
        Assert.Throws<ArgumentException>(() => model.ConvertVoice(Recording(0.1, Hop - 1), source));
    }
}
