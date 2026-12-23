using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>VoiceCraft's token rearrangement against §3.1–3.2 of its paper (Peng et al. 2024, arXiv:2403.16973).</summary>
public class VoiceCraftArrangementTests
{
    // Frame f, codebook k -> 10 f + k, both from 1, so that every code names its place.
    private static List<int[]> Frames(int count, int codebooks) => Enumerable.Range(1, count)
        .Select(f => Enumerable.Range(1, codebooks).Select(k => 10 * f + k).ToArray()).ToList();

    [Fact]
    public void CausalMasking_GivesThePapersExample()
    {
        // §3.1: X = (X1 … X6), mask X2 to X4: Y = (X1; <M1>; X5, X6, EOU; <M1>; X2, X3, X4, EOS). One codebook, so a delayed
        // span is the span after one row of [empty].
        var arrangement = new VoiceCraftArrangement(1, 100);
        int e = arrangement.Empty;
        var rows = arrangement.Arrange(Frames(6, 1), new[] { new FrameSpan(1, 3) }).Select(r => r[0]).ToArray();
        Assert.Equal(new[] { e, 11, -1, e, 51, 61, arrangement.EndOfUtterance, -1, e, 21, 31, 41, arrangement.EndOfSpan }, rows);
    }

    [Fact]
    public void DelayedStacking_FollowsEquation1()
    {
        var arrangement = new VoiceCraftArrangement(3, 100);
        int e = arrangement.Empty;
        var rows = arrangement.Delay(Frames(2, 3));
        Assert.Equal(new[]
        {
            new[] { e, e, e },
            new[] { 11, e, e },
            new[] { 21, 12, e },
            new[] { e, 22, 13 },
            new[] { e, e, 23 },
        }, rows);
        Assert.Equal(Frames(2, 3), arrangement.Undelay(rows));
    }

    [Fact]
    public void Context_IsThePrefixOfTheTrainingSequence()
    {
        var arrangement = new VoiceCraftArrangement(4, 200);
        var spans = new[] { new FrameSpan(0, 2), new FrameSpan(5, 3) };
        var frames = Frames(10, 4);
        var context = arrangement.ArrangeContext(frames, spans);
        Assert.Equal(context, arrangement.Arrange(frames, spans).Take(context.Count));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(700)]
    public void DrawnSpans_StayInside_AndDontTouch(int frames)
    {
        var random = new Random(3);
        for (int i = 0; i < 500; i++)
        {
            var spans = VoiceCraftArrangement.DrawSpans(frames, 1.0, 1, 3, 600, random);
            Assert.InRange(spans.Count, 1, 3);
            int previous = -1;
            foreach (var span in spans)
            {
                Assert.InRange(span.Length, 1, 600);
                Assert.True(span.Start > previous);
                Assert.True(span.End <= frames);
                previous = span.End;
            }
        }
    }

    [Fact]
    public void SpanCount_HasTheTruncatedPoissonDistribution()
    {
        // Poisson(1) on 1 … 3: weights 1, 1/2, 1/6, so 0.6, 0.3, 0.1.
        var random = new Random(5);
        const int draws = 40000;
        var counts = new int[4];
        for (int i = 0; i < draws; i++) counts[VoiceCraftArrangement.DrawSpans(5000, 1.0, 1, 3, 600, random).Count]++;
        Assert.InRange(counts[1] / (double)draws, 0.59, 0.61);
        Assert.InRange(counts[2] / (double)draws, 0.29, 0.31);
        Assert.InRange(counts[3] / (double)draws, 0.09, 0.11);
    }
}
