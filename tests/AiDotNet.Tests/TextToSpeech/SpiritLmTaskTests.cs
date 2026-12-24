using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.MultiModal;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// SpiritLM's tasks on the tiny fixture: the release's tokenizer layout, training on written token sequences, the vocoder's,
/// SpeechProp's and SONAR's training, and cloning. The steps that are not available are in <see cref="SpiritLMTests"/>.
/// </summary>
public class SpiritLmTaskTests
{
    [Fact(Timeout = 60000)]
    public async Task Tokenizer_EncodesAsTheReleaseDoes()
    {
        await Task.Yield();
        var model = SpiritLmFixture.Tts<double>();
        foreach (var e in SpiritLmFixture.TokenizerReference["tiny"]!)
        {
            Assert.Equal(e["ids"]!.Select(v => (int)v).ToArray(), model.Encode((string)e["text"]!));
            Assert.Equal((string)e["decoded"]!, model.Tokenizer.Decode(model.Encode((string)e["text"]!).Skip(1)));
        }
        // Gated on the released tokenizer.model (spirit-lm-expressive-7b).
        if (Environment.GetEnvironmentVariable("SPIRITLM_TOKENIZER") is { Length: > 0 } path && File.Exists(path))
        {
            var real = new SentencePieceModel(File.ReadAllBytes(path));
            Assert.Equal((int)SpiritLmFixture.TokenizerReference["real_pieces"]!, real.Count);
            foreach (var e in SpiritLmFixture.TokenizerReference["real"]!)
            {
                var ids = new[] { real.BosId }.Concat(real.Encode((string)e["text"]!)).ToArray();
                Assert.Equal(e["ids"]!.Select(v => (int)v).ToArray(), ids);
            }
        }
    }

    [Fact(Timeout = 600000)]
    public async Task EachObjective_FallsWithTraining()
    {
        await Task.Yield();
        var model = SpiritLmFixture.Tts<double>();
        foreach (var sequence in new[] { model.TextSequence("the cat sat"), "[Speech][Hu1][Hu7][Hu3]", "[Text]the cat [Speech][Hu1][Hu7][Text]the mat" })
        {
            double first = Convert.ToDouble(model.TrainSequence(sequence)), last = first;
            for (int i = 0; i < 8; i++) last = Convert.ToDouble(model.TrainSequence(sequence));
            Assert.True(last < first, $"{sequence}: {first} then {last}");
        }
    }

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task VocoderTraining_LowersTheGeneratorLoss(bool expressive)
    {
        await Task.Yield();
        var options = SpiritLmFixture.Options(expressive);
        options.IncludeVocoderDiscriminators = true;
        // One fixed segment of four units (the release trains on segments of whole units): each step sees the same example.
        options.VocoderSegmentSize = 4 * 640;
        using var model = SpiritLmFixture.Tts<double>(options);
        var (units, pitch, styles) = model.SpeechUnits(SpiritLmFixture.Tones<double>(0.6));
        var full = SpiritLmFixture.Tones<double>(0.6);
        var speech = new Tensor<double>(new[] { 4 * 640 }, new Vector<double>(full.ToArray().Take(4 * 640).ToArray()));
        units = units.Take(4).ToArray();
        pitch = pitch?.Take(2).ToArray();
        styles = styles?.Take(1).ToArray();
        double first = Convert.ToDouble(model.TrainVocoder(speech, units, pitch, styles, speaker: 2, style: expressive ? null : 3)), last = first;
        for (int i = 0; i < 3; i++) last = Convert.ToDouble(model.TrainVocoder(speech, units, pitch, styles, speaker: 2, style: expressive ? null : 3));
        Assert.True(last < first, $"{first} then {last}");
    }

    [Fact(Timeout = 600000)]
    public async Task ClonesKeepThePitchCodebook()
    {
        await Task.Yield();
        using var model = SpiritLmFixture.Tts<double>(SpiritLmFixture.Options(expressive: true));
        var speech = SpiritLmFixture.Tones<double>(1.0);
        var codebook = model.PitchQuantizer.Codebook;
        codebook[0, 0] = 1.25;
        codebook[1, 1] = -0.75;
        using var clone = (SpiritLM<double>)model.Clone();
        Assert.NotSame(codebook, clone.PitchQuantizer.Codebook);
        Assert.Equal(1.25, clone.PitchQuantizer.Codebook[0, 0]);
        Assert.Equal(-0.75, clone.PitchQuantizer.Codebook[1, 1]);
        Assert.Equal(model.SpeechUnits(speech).Pitch, clone.SpeechUnits(speech).Pitch);
    }

    [Fact(Timeout = 600000)]
    public async Task SonarExpressive_PretrainAndFinetuneLowerTheirLoss()
    {
        await Task.Yield();
        var model = SpiritLmFixture.SpeechPropModel<double>();
        var audio = SpiritLmFixture.Tones<double>(1.0);
        var semantic = new Tensor<double>(new[] { 16 }, new Vector<double>(Enumerable.Range(0, 16).Select(i => Math.Sin(i)).ToArray()));
        foreach (bool finetune in new[] { false, true })
        {
            double first = Convert.ToDouble(model.TrainSonarExpressive(audio, semantic, finetune)), last = first;
            for (int i = 0; i < 10; i++) last = Convert.ToDouble(model.TrainSonarExpressive(audio, semantic, finetune));
            Assert.True(last < first, $"{(finetune ? "fine-tuning" : "pre-training")}: {first} then {last}");
        }
        var speech = model.SonarExpressiveSpeech(semantic, audio, maxFrames: 8);
        Assert.All(speech.ToArray(), v => Assert.False(double.IsNaN(v)));
    }

    [Fact(Timeout = 600000)]
    public async Task SpeechPropStyles_TrainFitAndTokenize()
    {
        await Task.Yield();
        var model = SpiritLmFixture.SpeechPropModel<double>();
        var recordings = new[] { SpiritLmFixture.Tones<double>(2.0, 150, 400), SpiritLmFixture.Tones<double>(2.0, 260, 700) };
        double first = Convert.ToDouble(model.TrainSpeechPropStyle(recordings[0], 2)), last = first;
        for (int i = 0; i < 8; i++)
        {
            model.TrainSpeechPropStyle(recordings[1], 4);
            last = Convert.ToDouble(model.TrainSpeechPropStyle(recordings[0], 2));
        }
        Assert.True(last < first, $"{first} then {last}");
        model.FitStyleCentroids(recordings.Concat(new[] { SpiritLmFixture.Tones<double>(2.0, 200, 520) }));
        var (_, _, styles) = model.SpeechUnits(recordings[0]);
        Assert.NotNull(styles);
        Assert.Equal(2, styles!.Length);
        Assert.All(styles, s => Assert.InRange(s, 0, 3));
        // The fitted centroids are model state: a clone tokenizes alike.
        var clone = (SpiritLM<double>)model.Clone();
        Assert.Equal(model.SpeechUnits(recordings[1]).Style, clone.SpeechUnits(recordings[1]).Style);
    }

    [Fact(Timeout = 600000)]
    public async Task SonarTextConditioning_EmbedsAndTrains()
    {
        await Task.Yield();
        var model = SpiritLmFixture.SpeechPropModel<double>();
        var a = model.SonarEmbedding("the cat sat", "eng_Latn");
        Assert.Equal(16, a.Length);
        Assert.Equal(a.ToArray(), model.SonarEmbedding("the cat sat", "eng_Latn").ToArray());
        Assert.NotEqual(a.ToArray(), model.SonarEmbedding("hello there", "eng_Latn").ToArray());
        Assert.NotEqual(a.ToArray(), model.SonarEmbedding("the cat sat", "fra_Latn").ToArray());
        var audio = SpiritLmFixture.Tones<double>(1.0);
        double first = Convert.ToDouble(model.TrainSonarExpressive(audio, "the cat sat", "eng_Latn", false)), last = first;
        for (int i = 0; i < 10; i++) last = Convert.ToDouble(model.TrainSonarExpressive(audio, "the cat sat", "eng_Latn", false));
        Assert.True(last < first, $"{first} then {last}");
    }

}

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
