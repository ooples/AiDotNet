using System.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.DescriptionBased;
using AiDotNet.TextToSpeech.FlowDiffusion;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Models that train behind a frozen, pretrained text encoder.</summary>
public class FrozenTextEncoderTests
{
    private sealed class Listener : TraceListener
    {
        public List<string> Lines { get; } = new();
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { lock (Lines) Lines.Add(message ?? string.Empty); }
        public int Count(string text) { lock (Lines) return Lines.Count(line => line.Contains(text)); }
    }

    private static E3TTS<double> E3(bool frozen = true)
    {
        var options = E3TTSPaperTests.TinyOptions();
        options.FreezeBert = frozen;
        return new E3TTS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1), options);
    }

    private static TtsTrainingSample<double> Sample(E3TTS<double> model, int samples) => new()
    {
        Tokens = model.TextToTokens("hello"), Text = "hello", SpeakerId = 1,
        Audio = new Tensor<double>(Enumerable.Range(0, samples).Select(i => 0.2 * Math.Sin(i * 0.02)).ToArray(), new[] { samples }),
    };

    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 0)]
    public void E3_TellsOnceThatItsFrozenEncoderIsRandom(bool frozen, int notices)
    {
        using var model = E3(frozen);
        using var listener = new Listener();
        Trace.Listeners.Add(listener);
        try
        {
            model.Train(Sample(model, 512));
            model.Train(Sample(model, 512));
        }
        finally { Trace.Listeners.Remove(listener); }
        Assert.Equal(notices, listener.Count("E3 TTS trains with a frozen BERT"));
    }

    /// <summary>The text covers the whole recording, so cutting the recording would pair words with no sound.</summary>
    [Fact]
    public void E3_RefusesARecordingLongerThanItsWindow()
    {
        using var model = E3();
        var error = Assert.Throws<ArgumentException>(() => model.EvaluateTrainingObjective(Sample(model, 4_097)));
        Assert.Contains(nameof(E3TTSOptions.TrainingWaveformSamples), error.Message);
        Assert.InRange(model.EvaluateTrainingObjective(Sample(model, 4_096)), 1e-6, 1e6);
    }

    [Fact]
    public void DiTTo_TellsOnceThatItsFrozenPartsAreRandom()
    {
        using var model = new DiTToTTS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), DiTToTTSPaperTests.TinyOptions()) { CurrentStage = DiTToTrainingStage.Diffusion };
        var sample = new TtsTrainingSample<double>
        {
            Tokens = model.TextToTokens("hi"), Text = "hi",
            Mel = new Tensor<double>(Enumerable.Range(0, 32).Select(i => -3 + 0.1 * Math.Sin(i)).ToArray(), new[] { 8, 4 }),
        };
        using var listener = new Listener();
        Trace.Listeners.Add(listener);
        try
        {
            model.Train(sample);
            model.Train(sample);
        }
        finally { Trace.Listeners.Remove(listener); }
        Assert.Equal(1, listener.Count("DiTTo-TTS trains with a frozen SpeechT5 text encoder"));
        Assert.Equal(1, listener.Count("DiTTo-TTS trains with a frozen Mel-VAE"));
    }

    [Fact]
    public void Parler_RefusesAMissingEncoderFile()
    {
        using var model = new ParlerTTS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), new ParlerTTSOptions
        {
            HiddenDim = 16, NumHeads = 2, NumDecoderLayers = 1, FeedForwardDim = 32, NumCodebooks = 3, CodebookSize = 16, AudioVocabulary = 20,
            TextEncoderDim = 16, TextEncoderFeedForwardDim = 32, TextEncoderKeyValueDim = 8, TextEncoderHeads = 2, TextEncoderLayers = 1,
        });
        Assert.Throws<FileNotFoundException>(() => model.LoadTextEncoderWeights(Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".safetensors")));
    }
}
