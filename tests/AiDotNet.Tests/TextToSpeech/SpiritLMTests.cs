using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.MultiModal;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// SpiritLM's public entry points: the speech-token steps, generation and pitch-codebook training are not available and
/// say so; reading speech units, training on written sequences and cloning work.
/// </summary>
public class SpiritLMTests
{
    [Fact(Timeout = 120000)]
    public async Task UnavailableSteps_GiveAClearError()
    {
        await Task.Yield();
        var model = SpiritLmFixture.Tts<double>();
        var audio = SpiritLmFixture.Tones<double>(0.6);
        var text = SpiritLmContent<double>.FromText("hello there");
        var ids = AiDotNet.TextToSpeech.Latest.IndexTtsOps.Ids<double>(model.TokenizeText("hello there"));
        var sample = new TtsTrainingSample<double> { Tokens = ids, Audio = audio };
        var words = SpiritLmFixture.Words("the cat sat", 0.6);
        var calls = new Dictionary<string, Action>
        {
            ["Synthesize"] = () => model.Synthesize("hello there"),
            ["Predict"] = () => model.Predict(ids),
            ["Prompt"] = () => model.Prompt(new[] { text }, SpiritLmModality.Speech),
            ["Generate from inputs"] = () => model.Generate(new[] { text }, SpiritLmModality.Speech),
            ["Generate text"] = () => model.Generate("[Text]hello", SpiritLmModality.Text, 4),
            ["Generate speech"] = () => model.Generate("[Text]hello[Speech]", SpiritLmModality.Speech, 4),
            ["Generate either"] = () => model.Generate("[Text]hello", SpiritLmModality.Arbitrary, 4),
            ["Speak"] = () => model.Speak("[Hu1][Hu2]"),
            ["SpeechString"] = () => model.SpeechString(audio),
            ["SpeechSequence"] = () => model.SpeechSequence(audio),
            ["InterleavedSequence"] = () => model.InterleavedSequence(audio, words, new Random(3)),
            ["TrainSpeech"] = () => model.TrainSpeech(audio),
            ["TrainInterleaved"] = () => model.TrainInterleaved(audio, words),
            ["Train"] = () => model.Train(sample),
            ["EvaluateTrainingObjective"] = () => model.EvaluateTrainingObjective(sample),
        };
        foreach (var call in calls)
        {
            var error = Record.Exception(call.Value);
            Assert.True(error is NotSupportedException, $"{call.Key}: {error}");
            Assert.Contains("is not available in this version", error?.Message);
        }
    }

    [Fact]
    public void UnavailableSteps_ValidateArgumentsBeforeReportingAvailability()
    {
        using var model = SpiritLmFixture.Tts<double>();
        var words = SpiritLmFixture.Words("the cat", 0.5);
        // Null, as code without nullable checks can pass it.
        string missingText = new string[1].Single();
        var missingRecording = new Tensor<double>[1].Single();
        Assert.Throws<ArgumentNullException>(() => model.Generate(missingText, SpiritLmModality.Text, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Generate("prompt", SpiritLmModality.Text, 0));
        Assert.Throws<ArgumentException>(() => model.Generate(Array.Empty<SpiritLmContent<double>>(), SpiritLmModality.Speech));
        Assert.Throws<ArgumentNullException>(() => model.Speak(missingText));
        Assert.Throws<ArgumentNullException>(() => model.InterleavedSequence(missingRecording, words, new Random(1)));
        Assert.Throws<ArgumentNullException>(() => model.TrainPitchQuantizer(missingRecording));
    }

    [Fact(Timeout = 120000)]
    public async Task PitchCodebookTraining_GivesAClearError()
    {
        await Task.Yield();
        var model = SpiritLmFixture.Tts<double>(SpiritLmFixture.Options(expressive: true));
        var audio = SpiritLmFixture.Tones<double>(1.0);
        var error = Assert.Throws<NotSupportedException>(() => model.TrainPitchQuantizer(audio));
        Assert.Contains("pitch codebook", error.Message);
        error = Assert.Throws<NotSupportedException>(() => model.F0Of(audio.ToArray(), SpiritLmPitchExtractor.Yaapt));
        Assert.Contains("Fcpe", error.Message);
    }

    [Fact(Timeout = 300000)]
    public async Task AvailableSteps_StillWork()
    {
        await Task.Yield();
        var model = SpiritLmFixture.Tts<double>();
        var audio = SpiritLmFixture.Tones<double>(0.6);
        var units = model.SpeechUnits(audio).Hubert;
        Assert.NotEmpty(units);
        Assert.All(units, u => Assert.InRange(u, 0, SpiritLmFixture.Units));
        double first = Convert.ToDouble(model.TrainText("the cat sat")), last = first;
        for (int i = 0; i < 8; i++) last = Convert.ToDouble(model.TrainText("the cat sat"));
        Assert.True(last < first, $"{first} then {last}");
        var ids = model.GenerateIds(model.Encode("[Text]the"), new HashSet<int>(), 4, new Random(1));
        Assert.InRange(ids.Count, 1, 4);
        using var clone = (SpiritLM<double>)model.Clone();
        Assert.Equal(model.GetParameters().ToArray(), clone.GetParameters().ToArray());
        Assert.Equal(units, clone.SpeechUnits(audio).Hubert);
    }
}
