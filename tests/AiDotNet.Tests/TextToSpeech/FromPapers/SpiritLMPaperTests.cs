using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>
/// SPIRIT LM against the statements of its paper (Nguyen et al. 2024, arXiv:2402.05755). Nothing here comes from the
/// authors' program.
/// </summary>
public class SpiritLMPaperTests
{
    // Text tokens 0..9, [SPEECH] = 10, [TEXT] = 11, units 12..17.
    private static SpiritLMOptions Small() => new()
    {
        TextVocabularySize = 10, UnitCount = 6, HiddenDim = 16, NumHeads = 4, NumDecoderLayers = 2, IntermediateSize = 32,
        MaxSequenceLength = 64, MaxNewTokens = 12, TextSpanWords = new[] { 1, 2 }, SpeechSpanWords = new[] { 1, 1 },
        LearningRate = 1e-2,
    };

    private static SpiritLM<double> Create(SpiritLMOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1) { RandomSeed = 3 }, options);

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new SpiritLMOptions();
        Assert.Equal(501, o.UnitCount);                       // §3.1
        Assert.Equal(25, o.SampleRate / o.HopSize);            // HuBERT units at 25 Hz
        Assert.Equal(100000, o.RopeTheta);                     // Appendix A
        Assert.Equal(4096, o.MaxSequenceLength);               // Appendix A: 4k
        Assert.Equal(3e-5, o.LearningRate);                    // Appendix A
        Assert.Equal(new[] { 10, 30 }, o.TextSpanWords);       // Appendix A
        Assert.Equal(new[] { 5, 15 }, o.SpeechSpanWords);      // Appendix A
        Assert.Equal(0.8, o.Temperature);                      // Appendix D
        Assert.Equal(0.95, o.TopP);                            // Appendix D
        Assert.Equal(200, o.MaxNewTokens);                     // Appendix D: T→S
        o.Validate();
    }

    [Fact]
    public void Speech_IsDeduplicated_AfterItsModalityToken()
    {
        // §3.1: "[SPEECH][Hu262][Hu208]…" with repeated units merged.
        var model = Create(Small());
        Assert.Equal(new[] { 10, 12 + 3, 12 + 1, 12 + 3 }, model.SpeechSequence(new[] { 3, 3, 1, 1, 1, 3 }));
        Assert.Equal(new[] { 11, 4, 2 }, model.TextSequence(new[] { 4, 2 }));
    }

    [Fact]
    public void Interleaving_AlternatesWordSpans_AndKeepsEveryWordOnce()
    {
        var model = Create(Small());
        int[] text = { 1, 2, 3, 4, 5, 6 };
        int[] wordTokens = { 1, 2, 1, 2 };
        int[] units = { 0, 0, 1, 2, 2, 3, 4, 5 };
        int[] wordFrames = { 2, 2, 3, 1 };
        for (int seed = 0; seed < 20; seed++)
        {
            var ids = model.Interleave(text, wordTokens, units, wordFrames, new Random(seed));
            Assert.True(ids[0] == 10 || ids[0] == 11);
            // Modality tokens alternate.
            var markers = ids.Where(i => i == 10 || i == 11).ToList();
            for (int m = 1; m < markers.Count; m++) Assert.NotEqual(markers[m - 1], markers[m]);
            // Each word appears once, in order, in one modality: rebuild the word sequence from the spans.
            var words = new List<int>();
            int w = 0;
            for (int i = 0; i < ids.Count;)
            {
                bool speech = ids[i] == 10;
                int j = i + 1;
                while (j < ids.Count && ids[j] != 10 && ids[j] != 11) j++;
                var span = ids.Skip(i + 1).Take(j - i - 1).ToList();
                int tokens = 0, frames = 0, first = w;
                // Consume words until the span is covered.
                while (w < wordTokens.Length)
                {
                    tokens += wordTokens[w];
                    frames += wordFrames[w];
                    w++;
                    var expected = speech
                        ? model.SpeechSequence(units.Skip(wordFrames.Take(first).Sum()).Take(frames).ToList()).Skip(1).ToList()
                        : text.Skip(wordTokens.Take(first).Sum()).Take(tokens).ToList();
                    if (expected.SequenceEqual(span)) break;
                }
                for (int k = first; k < w; k++) words.Add(k);
                if (speech) Assert.Equal(1, w - first);       // speech spans of exactly one word here
                else Assert.InRange(w - first, 1, 2);          // text spans of one or two words
                i = j;
            }
            Assert.Equal(Enumerable.Range(0, wordTokens.Length), words);
        }
    }

    [Fact]
    public void TextToSpeech_PromptsWithTextThenSpeech_AndWritesOnlyUnits()
    {
        var model = Create(Small());
        Assert.Equal(new[] { 11, 5, 6, 10 }, model.Prompt(new[] { 5, 6 }));
        var units = model.Generate(new[] { 5, 6 });
        Assert.Equal(units, model.Generate(new[] { 5, 6 }));
        Assert.All(units, u => Assert.InRange(u, 0, 5));
        Assert.True(units.Length <= 12);
    }

    [Fact]
    public void Training_LowersTheObjective()
    {
        var model = Create(Small());
        var sample = new TtsTrainingSample<double>
        {
            Tokens = new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 }),
            CodecTokens = new Tensor<double>(new[] { 0.0, 0.0, 4.0, 2.0 }, new[] { 4, 1 }),
        };
        double before = model.EvaluateTrainingObjective(sample);
        for (int i = 0; i < 40; i++) model.Train(sample);
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < 0.5 * before, $"objective {before} -> {after}");
    }

    [Fact]
    public void Validate_RejectsBadSpans()
    {
        var o = Small();
        o.TextSpanWords = new[] { 3, 2 };
        Assert.Throws<ArgumentException>(() => o.Validate());
        o = Small();
        o.SpeechSpanWords = new[] { 0, 2 };
        Assert.Throws<ArgumentException>(() => o.Validate());
    }
}
