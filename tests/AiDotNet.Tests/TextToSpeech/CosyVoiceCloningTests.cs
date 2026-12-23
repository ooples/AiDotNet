using System;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.Interfaces;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Voice cloning by the CosyVoice models through <see cref="IVoiceCloner{T}"/>.</summary>
public class CosyVoiceCloningTests
{
    [Fact]
    public void Options_KeepTheReleased300MConfigurationAndCopyTheCloningSettings()
    {
        var options = new CosyVoiceOptions();

        Assert.Equal(51866, options.VocabSize);
        Assert.Equal(4096, options.CodebookSize);
        Assert.Equal(14, options.NumLLMLayers);
        Assert.Equal(192, options.SpeakerEmbeddingDim);
        Assert.Equal(3.0, options.MinReferenceDurationSec);

        var copy = new CosyVoiceOptions(options);
        options.HiftUpsampleRates[0] = 1;
        options.MinReferenceDurationSec = 9;
        options.ReferenceText = "changed";
        Assert.Equal(8, copy.HiftUpsampleRates[0]);
        Assert.Equal(3.0, copy.MinReferenceDurationSec);
        Assert.Equal(string.Empty, copy.ReferenceText);
        Assert.Equal("changed", new CosyVoiceOptions(options).ReferenceText);
        foreach (double invalid in new[] { -1, double.NaN, double.PositiveInfinity })
            Assert.Throws<ArgumentOutOfRangeException>(() => options.MinReferenceDurationSec = invalid);
    }

    [Fact]
    public void ExtractSpeakerEmbedding_IsTheXVectorOfTheRecording()
    {
        var options = SmallOptions();
        options.MinReferenceDurationSec = 0.1;
        using var model = new CosyVoice<double>(Architecture(), options);
        IVoiceCloner<double> cloner = model;
        var recording = new Tensor<double>(new[] { 4410 });
        for (int i = 0; i < recording.Length; i++) recording[i] = 0.3 * Math.Sin(2 * Math.PI * 180 * i / 22050.0);

        var embedding = cloner.ExtractSpeakerEmbedding(recording);

        Assert.Equal(cloner.SpeakerEmbeddingDim, embedding.Length);
        Assert.Equal(0.1, cloner.MinReferenceDuration);
        Assert.Equal(model.SpeakerEmbedding(recording, 22050).ToArray(), embedding.ToArray());
    }

    [Fact]
    public void SynthesizeWithVoice_UsesTheTranscriptItHasAndRestoresThePreviousVoice()
    {
        var options = SmallOptions();
        options.MinReferenceDurationSec = 0.001;
        using var model = new ProbeModel(Architecture(), options);
        var previous = new TtsVoice<double> { SpeakerEmbedding = new Tensor<double>(new[] { options.SpeakerEmbeddingDim }) };
        model.Voice = previous;
        var reference = new Tensor<double>(new[] { 32 });

        var audio = model.SynthesizeWithVoice("hello", reference);

        Assert.Equal(22050, model.ObservedSampleRate);
        Assert.Null(model.ObservedTranscript);
        Assert.Same(model.CreatedVoice, model.ObservedVoiceDuringSynthesis);
        Assert.Same(previous, model.Voice);
        Assert.Equal(new[] { 0.25, -0.25 }, audio.ToArray());

        options.ReferenceText = "the recording's words";
        model.SynthesizeWithVoice("hello", reference);
        Assert.Equal("the recording's words", model.ObservedTranscript);
        model.SynthesizeWithVoice("hello", "other words", reference);
        Assert.Equal("other words", model.ObservedTranscript);
        Assert.Same(previous, model.Voice);
    }

    [Fact]
    public void ExtractSpeakerEmbedding_RejectsAShortRecording()
    {
        var options = SmallOptions();
        options.MinReferenceDurationSec = 0.1;
        using var model = new CosyVoice<double>(Architecture(), options);
        var tooShort = new Tensor<double>(new[] { 2204 });

        var error = Assert.Throws<ArgumentException>(() => model.ExtractSpeakerEmbedding(tooShort));
        Assert.Contains("2205 samples", error.Message, StringComparison.Ordinal);
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        AiDotNet.Enums.InputType.OneDimensional,
        AiDotNet.Enums.NeuralNetworkTaskType.Regression,
        inputSize: 1,
        outputSize: 1);

    private static CosyVoiceOptions SmallOptions() => new()
    {
        TextEncoderDim = 16,
        LLMDim = 16,
        NumEncoderLayers = 1,
        NumLLMLayers = 1,
        NumHeads = 2,
        LmFeedForwardDim = 32,
        CodebookSize = 16,
        FlowDim = 16,
        FlowHeads = 2,
        FlowFeedForwardDim = 32,
        FlowEncoderLayers = 1,
        DecoderChannels = new[] { 16 },
        DecoderHeads = 2,
        DecoderHeadDim = 8,
        DecoderBlocks = 1,
        DecoderMidBlocks = 1,
        FlowTimesteps = 2,
        HiftBaseChannels = 16,
        HiftHarmonics = 2,
        SpeechTokenizerState = 16,
        SpeechTokenizerHeads = 2,
        SpeechTokenizerLayers = 1,
        SpeakerEncoderChannels = 8,
        SpeakerEncoderGrowthRate = 4,
        SpeakerEmbeddingDim = 8,
        MelChannels = 8,
        DropoutRate = 0,
        WarmupSteps = 1,
    };

    private sealed class ProbeModel : CosyVoice<double>
    {
        internal ProbeModel(NeuralNetworkArchitecture<double> architecture, CosyVoiceOptions options)
            : base(architecture, options)
        {
        }

        internal TtsVoice<double> CreatedVoice { get; } = new();
        internal int ObservedSampleRate { get; private set; }
        internal string? ObservedTranscript { get; private set; }
        internal TtsVoice<double>? ObservedVoiceDuringSynthesis { get; private set; }

        public override TtsVoice<double> CreateVoice(Tensor<double> recording, int sampleRate, string? transcript = null)
        {
            ObservedSampleRate = sampleRate;
            ObservedTranscript = transcript;
            return CreatedVoice;
        }

        public override Tensor<double> Synthesize(string text)
        {
            ObservedVoiceDuringSynthesis = Voice;
            var audio = new Tensor<double>(new[] { 2 });
            audio[0] = 0.25;
            audio[1] = -0.25;
            return audio;
        }
    }
}
