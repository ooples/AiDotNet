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
/// Llasa against the statements of its paper (Ye et al. 2025, arXiv:2502.04128) and the Llasa-1B model card. Nothing here
/// comes from the authors' program.
/// </summary>
public class LlasaPaperTests
{
    private static LlasaOptions Small() => new()
    {
        TextVocabularySize = 10, SpeechCodebookSize = 6, HiddenDim = 16, NumHeads = 4, KeyValueHeads = 2, NumDecoderLayers = 2,
        IntermediateSize = 32, RopeScalingFactor = 0, MaxSequenceLength = 24, TrainingSteps = 50, LearningRate = 1e-2,
    };

    private static Llasa<double> Create(LlasaOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1) { RandomSeed = 5 }, options);

    private static TtsTrainingSample<double> Sample() => new()
    {
        Tokens = new Tensor<double>(new[] { 1.0, 4.0, 7.0 }, new[] { 3 }),
        CodecTokens = new Tensor<double>(new[] { 2.0, 0.0, 5.0, 5.0, 1.0 }, new[] { 5, 1 }),
    };

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new LlasaOptions();
        Assert.Equal(65536, o.SpeechCodebookSize);          // §2.1: one FSQ codebook of 65,536 codes
        Assert.Equal(50, o.SampleRate / o.HopSize);          // 50 tokens a second at 16 kHz
        Assert.Equal(2048, o.MaxSequenceLength);             // §3.2.1
        Assert.Equal(5e-5, o.LearningRate);                  // §3.2.1
        Assert.Equal(193800, o.VocabSize + 4);               // Llasa-1B's configuration also has four unused special tokens
        o.Validate();
    }

    [Fact]
    public void TrainingSequence_PutsTextLeftSpeechRight_AndScoresOnlySpeech()
    {
        var model = Create(Small());
        var (ids, labels) = model.TrainingSequence(new[] { 1, 4, 7 }, new[] { 2, 0, 5 });
        // [TextStart] 1 4 7 [TextEnd] [SpeechStart] codes [SpeechEnd]; the markers follow the 10 text tokens.
        Assert.Equal(new[] { 10, 1, 4, 7, 11, 12, 14 + 2, 14 + 0, 14 + 5, 13 }, ids);
        Assert.Equal(new[] { -100, -100, -100, -100, -100, -100, 16, 14, 19, 13 }, labels);
        Assert.Equal(13, model.SpeechEnd);
    }

    [Fact]
    public void TrainingSequence_IsCroppedToTheLimit()
    {
        var options = Small();
        options.MaxSequenceLength = 8;
        var (ids, labels) = Create(options).TrainingSequence(new[] { 1, 4, 7 }, new[] { 2, 0, 5, 3 });
        Assert.Equal(8, ids.Length);
        Assert.Equal(new[] { 10, 1, 4, 7, 11, 12, 16, 14 }, ids);
        Assert.Equal(new[] { 16, 14 }, labels.Skip(6).ToArray());
    }

    [Fact]
    public void Generation_WritesOnlyCodes_AndIsReproducible()
    {
        var model = Create(Small());
        var a = model.Generate(new[] { 3, 2 });
        var b = model.Generate(new[] { 3, 2 });
        Assert.Equal(a, b);
        Assert.All(a, c => Assert.InRange(c, 0, 5));
        // Prompt of 6 tokens; at most 24 − 6 tokens follow, the last of which may be the end marker.
        Assert.True(a.Length <= 18);
    }

    [Fact]
    public void Training_LowersTheObjective()
    {
        var model = Create(Small());
        var sample = Sample();
        double before = model.EvaluateTrainingObjective(sample);
        for (int i = 0; i < 30; i++) model.Train(sample);
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < 0.5 * before, $"objective {before} -> {after}");
    }

    [Fact]
    public void Validate_RejectsHeadsThatDoNotDivide()
    {
        var o = Small();
        o.NumHeads = 3;
        Assert.Throws<ArgumentException>(() => o.Validate());
        o = Small();
        o.KeyValueHeads = 3;
        Assert.Throws<ArgumentException>(() => o.Validate());
    }

    [Fact]
    public void Predict_WithoutCodec_ReturnsCodes_AndSynthesisAsksForOne()
    {
        var model = Create(Small());
        var codes = model.Predict(new Tensor<double>(new[] { 3.0, 2.0 }, new[] { 2 }));
        Assert.Equal(2, codes.Rank);
        Assert.Equal(1, codes.Shape[1]);
        Assert.Throws<InvalidOperationException>(() => model.DecodeFromTokens(codes));
    }

    [Fact]
    public void Layout_TakesTheReleasedCheckpointsIds()
    {
        // Llasa-1B's published tokenizer configuration: 128,256 text tokens, eight markers, then the 65,536 codes.
        var o = new LlasaOptions
        {
            VocabSize = 193800, TextStartId = 128258, TextEndId = 128259, SpeechStartId = 128260, SpeechEndId = 128261,
            SpeechTokenOffset = 128264,
        };
        o.Validate();
        Assert.Equal(128256, o.TextVocabularySize);
        Assert.Equal(193800, new LlasaOptions(o).VocabSize);
    }

    [Fact]
    public void Layout_IsUsedInSequencesAndDraws()
    {
        // Text 0..9, unused 10..11, markers 12..15, unused 16, codes 17..22, vocabulary 23.
        var options = Small();
        options.VocabSize = 23;
        options.TextStartId = 12;
        options.TextEndId = 13;
        options.SpeechStartId = 14;
        options.SpeechEndId = 15;
        options.SpeechTokenOffset = 17;
        options.TextPrefixIds = new[] { 1 };
        options.SpeechPrefixIds = new[] { 2, 3 };
        var model = Create(options);
        var (ids, labels) = model.TrainingSequence(new[] { 7 }, new[] { 4 });
        Assert.Equal(new[] { 1, 12, 7, 13, 2, 3, 14, 21, 15 }, ids);
        Assert.Equal(new[] { -100, -100, -100, -100, -100, -100, -100, 21, 15 }, labels);
        Assert.All(model.Generate(new[] { 7 }), c => Assert.InRange(c, 0, 5));
    }

    [Fact]
    public void Validate_RejectsOverlappingIds()
    {
        var o = Small();
        o.SpeechEndId = 15;   // the first code (10 + 4 = 14 … 19)
        Assert.Throws<ArgumentException>(() => o.Validate());
        o = Small();
        o.TextStartId = 5;    // a text token
        Assert.Throws<ArgumentException>(() => o.Validate());
        o = Small();
        o.SpeechEndId = o.TextEndId = 13;
        Assert.Throws<ArgumentException>(() => o.Validate());
    }

    [Fact]
    public void BestOfN_KeepsTheHighestScore()
    {
        var model = Create(Small());
        // Score: the count of code 3, so the result has at least as many 3s as every candidate.
        Func<int[], double> score = codes => codes.Count(c => c == 3);
        var best = model.BestOfN(new[] { 3, 2 }, 6, score);
        for (int k = 1; k <= 6; k++)
            Assert.True(score(best) >= score(model.BestOfN(new[] { 3, 2 }, k, score)));
    }

    [Fact]
    public void BeamSearch_ReturnsCodesOnly_WithAndWithoutTheHandOver()
    {
        var model = Create(Small());
        Func<int[], double> score = codes => codes.Length == 0 ? double.NegativeInfinity : codes.Count(c => c == 3) / (double)codes.Length;
        var searched = model.BeamSearch(new[] { 3, 2 }, score, beamWidth: 2, candidatesPerBeam: 3, tokensPerStep: 4, searchedCodes: null,
            finalScore: score);
        Assert.All(searched, c => Assert.InRange(c, 0, 5));
        Assert.True(searched.Length <= 24 - 6);
        var narrow = model.BeamSearch(new[] { 3, 2 }, score, beamWidth: 1, candidatesPerBeam: 1, tokensPerStep: 4, searchedCodes: null,
            finalScore: score);
        Assert.All(narrow, c => Assert.InRange(c, 0, 5));
        var partial = model.BeamSearch(new[] { 3, 2 }, score, beamWidth: 2, candidatesPerBeam: 3, tokensPerStep: 4, searchedCodes: 4,
            finalScore: codes => -codes.Length);
        Assert.All(partial, c => Assert.InRange(c, 0, 5));
    }
}
