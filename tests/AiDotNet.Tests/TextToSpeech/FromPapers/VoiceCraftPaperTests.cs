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
/// VoiceCraft against the statements of its paper (Peng et al. 2024, arXiv:2403.16973). Nothing here comes from the authors'
/// program.
/// </summary>
public class VoiceCraftPaperTests
{
    private const int K = 3, Size = 5;

    private static VoiceCraftOptions Small() => new()
    {
        HiddenDim = 16, NumHeads = 4, NumDecoderLayers = 2, FeedForwardDim = 32, Codebooks = K, CodebookSize = Size,
        CodebookWeights = new[] { 5.0, 1.0, 0.5 }, VocabSize = 6, MaxSpanFrames = 4, MaxGeneratedFrames = 6, SpeechCandidates = 3,
        EditMargins = new[] { 0.0, 0.02, 0.04 }, EditDiscardLongest = 1, HopSize = 320, LearningRate = 0.05,
    };

    private static VoiceCraft<double> Create(VoiceCraftOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: K) { RandomSeed = 9 }, options);

    private static List<int[]> Recording(int frames) =>
        Enumerable.Range(0, frames).Select(f => Enumerable.Range(0, K).Select(c => (f + 2 * c) % Size).ToArray()).ToList();

    private static Tensor<double> Codes(List<int[]> frames)
    {
        var t = new Tensor<double>(new[] { frames.Count, K });
        for (int f = 0; f < frames.Count; f++)
            for (int c = 0; c < K; c++) t[f, c] = frames[f][c];
        return t;
    }

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new VoiceCraftOptions();
        Assert.Equal(16, o.NumDecoderLayers);                       // §5.1
        Assert.Equal(2048, o.HiddenDim);
        Assert.Equal(8192, o.FeedForwardDim);
        Assert.Equal(4, o.Codebooks);
        Assert.Equal(2048, o.CodebookSize);
        Assert.Equal(50, o.SampleRate / o.HopSize);                  // 50 Hz at 16 kHz
        Assert.Equal(new[] { 5, 1, 0.5, 0.1 }, o.CodebookWeights);
        Assert.Equal(600, o.MaxSpanFrames);
        Assert.Equal(0.8, o.TopP);
        Assert.Equal(1.0, o.Temperature);
        Assert.Equal(10, o.EditMargins.Length);                      // 0.05 … 0.14 in steps of 0.01
        Assert.Equal(0.05, o.EditMargins[0], 12);
        Assert.Equal(0.14, o.EditMargins[9], 12);
        Assert.Equal(4, o.EditDiscardLongest);
        Assert.Equal(5, o.SpeechCandidates);
        Assert.Equal(0.05, o.LearningRate);                          // Appendix C
        o.Validate();
    }

    [Fact]
    public void Validate_RejectsHeadsThatDoNotDivideTheWidth()
    {
        var o = new VoiceCraftOptions { NumHeads = 12 };             // the paper's 12 heads of a 2048 width
        Assert.Throws<ArgumentException>(() => o.Validate());
    }

    [Fact]
    public void Eden_FollowsAppendixC()
    {
        var o = new VoiceCraftOptions();
        // Step 0: warmup factor 0.5, both other factors 1.
        Assert.Equal(0.5, o.EdenFactor(0), 12);
        // Step 250: halfway through the warmup.
        double t = 250, s = 3000;
        Assert.Equal(Math.Pow((t * t + s * s) / (s * s), -0.25) * 0.75, o.EdenFactor(250), 12);
        // Step 9000: pseudo-epoch 3, warmup done.
        t = 9000;
        double e = 3, eps = 4;
        Assert.Equal(Math.Pow((t * t + s * s) / (s * s), -0.25) * Math.Pow((e * e + eps * eps) / (eps * eps), -0.25), o.EdenFactor(9000), 12);
    }

    [Fact]
    public void Fill_WritesTheDelayedStructure_AndOnlyCodes()
    {
        var model = Create(Small());
        var arrangement = new VoiceCraftArrangement(K, Size);
        var recording = Recording(5);
        var spans = new[] { new FrameSpan(1, 2) };
        var context = arrangement.ArrangeContext(recording, spans);
        var filled = model.Fill(new[] { 1, 2, 3 }, context, 1, new Random(4), false);
        Assert.Single(filled);
        Assert.InRange(filled[0].Count, 0, 6);
        Assert.All(filled[0], frame => Assert.All(frame, code => Assert.InRange(code, 0, Size - 1)));
    }

    [Fact]
    public void Speak_IsReproducible_AndWritesCodes()
    {
        var model = Create(Small());
        model.Voice = new TtsVoice<double>
        {
            ReferenceCodecTokens = Codes(Recording(4)), ReferenceTokens = new Tensor<double>(new[] { 4.0, 5.0 }, new[] { 2 }),
        };
        var a = model.Speak(new[] { 1, 2 });
        var b = model.Speak(new[] { 1, 2 });
        Assert.Equal(a.Count, b.Count);
        for (int f = 0; f < a.Count; f++) Assert.Equal(a[f], b[f]);
        Assert.All(a, frame => Assert.All(frame, code => Assert.InRange(code, 0, Size - 1)));
        Assert.True(a.Count <= 6);
    }

    [Fact]
    public void Edit_KeepsTheFramesOutsideTheWidenedSpans()
    {
        var model = Create(Small());
        var recording = Recording(12);
        var edited = model.Edit(new[] { 1, 2, 3 }, recording, new[] { new FrameSpan(5, 2) });
        // The widest margin, 0.04 s, is 2 frames at 50 Hz, so frames 0–2 and 9–11 are never touched.
        for (int f = 0; f < 3; f++) Assert.Equal(recording[f], edited[f]);
        for (int f = 0; f < 3; f++) Assert.Equal(recording[recording.Count - 1 - f], edited[edited.Count - 1 - f]);
    }

    [Fact]
    public void Widen_AddsTheMarginAndMergesTouchingSpans()
    {
        var widened = VoiceCraft<double>.Widen(new[] { new FrameSpan(2, 2), new FrameSpan(7, 1), new FrameSpan(14, 1) }, 2, 15);
        Assert.Equal(new[] { new FrameSpan(0, 10), new FrameSpan(12, 3) }, widened);
    }

    [Fact]
    public void Splice_ReplacesEachSpan()
    {
        var recording = Recording(6);
        var a = new List<int[]> { new[] { 9, 9, 9 } };
        var b = new List<int[]>();
        var spliced = VoiceCraft<double>.Splice(recording, new[] { new FrameSpan(1, 2), new FrameSpan(4, 1) }, new[] { a, b });
        Assert.Equal(new[] { recording[0], a[0], recording[3], recording[5] }, spliced);
    }

    [Fact]
    public void Objective_SkipsMaskRowsAndEmpty()
    {
        // With every codebook weight 0 but the last, and a last codebook whose rows are all [empty] or mask rows, nothing is
        // scored: an utterance of one frame delays to [empty] in the last codebook except on its one code row.
        var options = Small();
        options.CodebookWeights = new[] { 0.0, 0.0, 1.0 };
        var model = Create(options);
        var arrangement = new VoiceCraftArrangement(K, Size);
        var rows = new List<int[]> { arrangement.MaskRow(0) };
        rows.AddRange(arrangement.Delay(new List<int[]> { new[] { 1, 2, 3 } }).Take(K - 1));
        // Rows 1 … K − 1 of a one-frame span hold [empty] in the last codebook.
        Assert.All(rows.Skip(1), row => Assert.Equal(arrangement.Empty, row[K - 1]));
        Assert.Equal(0.0, model.Objective(new[] { 1 }, rows)[0]);
    }

    [Fact]
    public void Training_LowersTheObjective()
    {
        var options = Small();
        options.LearningRate = 0.02;
        var model = Create(options);
        var sample = new TtsTrainingSample<double> { Tokens = new Tensor<double>(new[] { 1.0, 3.0, 2.0 }, new[] { 3 }), CodecTokens = Codes(Recording(6)) };
        double before = model.EvaluateTrainingObjective(sample);
        for (int i = 0; i < 40; i++) model.Train(sample);
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < 0.7 * before, $"objective {before} -> {after}");
    }

    private static VoiceCraftOptions WithSymbols()
    {
        var o = Small();
        o.TextSymbols = new[] { "a", "b", "c", "d", "e", "f" };
        return o;
    }

    [Fact]
    public void EditCodes_KeepsTheRest_ForReplacementAndInsertion()
    {
        var model = Create(WithSymbols());
        var recording = Recording(12);
        foreach (var span in new[] { new SpeechEditFrameSpan(5, 2), new SpeechEditFrameSpan(6, 0) })
        {
            var edited = model.EditCodes(Codes(recording), "a b c", new[] { span });
            Assert.Equal(K, edited.Shape[1]);
            int frames = edited.Shape[0];
            for (int f = 0; f < 3; f++)
                for (int c = 0; c < K; c++)
                {
                    Assert.Equal(recording[f][c], edited[f, c]);
                    Assert.Equal(recording[11 - f][c], edited[frames - 1 - f, c]);
                }
        }
    }

    [Theory]
    [InlineData(-1, 2, 5, 1)]     // before the recording
    [InlineData(1, -2, 5, 1)]     // negative length
    [InlineData(1, 2, 11, 2)]     // past the end
    [InlineData(1, 5, 5, 1)]      // overlap
    [InlineData(6, 1, 2, 1)]      // out of order
    public void EditCodes_RejectsBadSpans(int start, int count, int start2, int count2)
    {
        var model = Create(WithSymbols());
        Assert.Throws<ArgumentException>(() => model.EditCodes(Codes(Recording(12)), "a b",
            new[] { new SpeechEditFrameSpan(start, count), new SpeechEditFrameSpan(start2, count2) }));
    }

    [Fact]
    public void EditCodes_RejectsNoSpansAndTooMany()
    {
        var model = Create(WithSymbols());
        Assert.Throws<ArgumentException>(() => model.EditCodes(Codes(Recording(12)), "a", Array.Empty<SpeechEditFrameSpan>()));
        Assert.Throws<ArgumentException>(() => model.EditCodes(Codes(Recording(12)), "a",
            Enumerable.Range(0, 4).Select(i => new SpeechEditFrameSpan(2 * i, 1)).ToArray()));
    }

    [Fact]
    public void Seconds_BecomeEveryFrameTouched()
    {
        var frames = VoiceCraft<double>.ToFrames(new[]
        {
            new SpeechEditSpan(0.03, 0.05), new SpeechEditSpan(0.05, 0.14), new SpeechEditSpan(0.2, 0.2), new SpeechEditSpan(0.31, 0.5),
        }, 50, 20);
        // 0.03–0.05 s touches frames 1 and 2; the next starts within frame 2, which the first keeps; 0.14 s is boundary 7.
        Assert.Equal(new[] { (1, 2), (3, 4), (10, 0), (15, 5) }, frames.Select(f => (f.StartFrame, f.FrameCount)).ToArray());
    }
}
