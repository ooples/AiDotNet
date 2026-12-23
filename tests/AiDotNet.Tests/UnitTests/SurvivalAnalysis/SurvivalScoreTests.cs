using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>The scores for censored data on cases worked out by hand, and the properties the papers give them.</summary>
public class SurvivalScoreTests
{
    private const CensoringWeightTies Before = CensoringWeightTies.BeforeCensoring;
    private const CensoringWeightTies At = CensoringWeightTies.AtCensoring;

    // One event at 1, an event and a censoring together at 2, one event at 3. At 2 the event leaves first, so one of the
    // two subjects still at risk is censored: G = 1/2 from 2 on.
    private static readonly double[] TiedTimes = { 1, 2, 2, 3 };
    private static readonly int[] TiedEvents = { 1, 1, 0, 1 };

    private static SurvivalScoring Score(double[] times, int[] events, CensoringWeightTies ties = Before) =>
        new(times, events, CensoringDistribution.Estimate(times, events), ties);

    private static (double[] Times, int[] Events, double[] Risk) Simulated(int n, double censoredShare, int seed)
    {
        var random = new Random(seed);
        var times = new double[n];
        var events = new int[n];
        var risk = new double[n];
        for (int i = 0; i < n; i++)
        {
            // Whole numbers, so that many events and censorings share a time and many risks are equal.
            times[i] = random.Next(1, 30);
            events[i] = random.NextDouble() < censoredShare ? 0 : 1;
            risk[i] = Math.Round(random.NextDouble() * 10 - times[i] / 5);
        }

        return (times, events, risk);
    }

    [Fact]
    public void CensoringCurve_EventsLeaveBeforeCensoringsAtTheSameTime()
    {
        var censoring = CensoringDistribution.Estimate(TiedTimes, TiedEvents);

        Assert.Equal(1.0, censoring.At(1.5), 15);
        Assert.Equal(1.0, censoring.Before(2), 15);
        Assert.Equal(0.5, censoring.At(2), 15);
        Assert.Equal(0.5, censoring.At(100), 15);
    }

    [Fact]
    public void Weights_WithATie_FollowTheSetting()
    {
        Assert.Equal(new[] { 1.0, 1.0, 0.0, 2.0 }, Score(TiedTimes, TiedEvents, Before).Weights(2));
        Assert.Equal(new[] { 1.0, 2.0, 0.0, 2.0 }, Score(TiedTimes, TiedEvents, At).Weights(2));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.3)]
    [InlineData(0.9)]
    public void Weights_BeforeCensoring_AddUpToTheNumberOfSubjects(double censoredShare)
    {
        var (times, events, _) = Simulated(200, censoredShare, 5);
        var scoring = Score(times, events);

        for (double t = 0; t < times.Max(); t += 0.5)
        {
            Assert.Equal(200.0, scoring.Weights(t).Sum(), 9);
        }
    }

    [Fact]
    public void BrierScore_WithATie_MatchesTheHandCalculation()
    {
        var survival = new[] { 0.0, 0.5, 0.3, 1.0 };

        Assert.Equal(0.25 / 4, Score(TiedTimes, TiedEvents, Before).BrierScores(survival, new[] { 2.0 })[0], 15);
        Assert.Equal(0.5 / 4, Score(TiedTimes, TiedEvents, At).BrierScores(survival, new[] { 2.0 })[0], 15);
    }

    [Fact]
    public void BrierScore_WithoutCensoring_IsTheMeanSquaredError()
    {
        var times = new[] { 1.0, 2, 3, 4 };
        var scoring = Score(times, new[] { 1, 1, 1, 1 });

        double score = scoring.BrierScores(new[] { 0.1, 0.4, 0.6, 0.8 }, new[] { 2.0 })[0];

        Assert.Equal((0.01 + 0.16 + 0.16 + 0.04) / 4, score, 15);
        // Everybody had the event by 5, so the score stays defined there.
        Assert.Equal(0.25, scoring.BrierScores(new[] { 0.5, 0.5, 0.5, 0.5 }, new[] { 5.0 })[0], 15);
    }

    [Fact]
    public void IntegratedBrierScore_IsTheTrapezoidalMean()
    {
        var scoring = Score(new[] { 1.0, 2, 4, 5 }, new[] { 1, 1, 1, 1 });
        var survival = new[] { 0.9, 0.5, 0.2, 0.9, 0.5, 0.2, 0.9, 0.5, 0.2, 0.9, 0.5, 0.2 };
        var at = new[] { 1.0, 2.0, 4.0 };

        double[] scores = scoring.BrierScores(survival, at);
        double expected = (0.5 * (scores[0] + scores[1]) * 1 + 0.5 * (scores[1] + scores[2]) * 2) / 3;

        Assert.Equal((0.81 + 3 * 0.01) / 4, scores[0], 15);
        Assert.Equal(expected, scoring.IntegratedBrierScore(survival, at), 15);
        Assert.Equal(0.25, scoring.IntegratedBrierScore(new[] { 0.5, 0.5, 0.5, 0.5 }, new[] { 2.0 }), 15);
    }

    [Fact]
    public void ConcordanceIndex_WithATie_MatchesTheHandCalculation()
    {
        // The event at 1 is above all three others. The event at 2 has the lowest risk and is compared with the subject
        // censored at 2 and the one at 3: two wrong pairs, with the weight 1 or 2² = 4 each.
        var risk = new[] { 4.0, 1, 3, 2 };

        Assert.Equal(3.0 / 5, Score(TiedTimes, TiedEvents, Before).ConcordanceIndex(risk, null), 15);
        Assert.Equal(3.0 / 11, Score(TiedTimes, TiedEvents, At).ConcordanceIndex(risk, null), 15);
        Assert.Equal(1.0, Score(TiedTimes, TiedEvents, Before).ConcordanceIndex(risk, 2), 15);
    }

    [Theory]
    [InlineData(0.0, null)]
    [InlineData(0.4, null)]
    [InlineData(0.4, 12.0)]
    [InlineData(0.95, 20.0)]
    public void ConcordanceIndex_EqualsTheSumOverAllPairs(double censoredShare, double? tau)
    {
        var (times, events, risk) = Simulated(300, censoredShare, 11);
        var censoring = CensoringDistribution.Estimate(times, events);
        double pairs = 0;
        double concordant = 0;
        for (int i = 0; i < times.Length; i++)
        {
            for (int j = 0; j < times.Length; j++)
            {
                bool outlived = times[j] > times[i] || (times[j] == times[i] && events[j] == 0);
                if (events[i] == 0 || !outlived || times[i] >= (tau ?? double.PositiveInfinity)) continue;
                double weight = Math.Pow(censoring.Before(times[i]), -2);
                pairs += weight;
                concordant += weight * (risk[i] > risk[j] ? 1 : risk[i] == risk[j] ? 0.5 : 0);
            }
        }

        Assert.Equal(concordant / pairs, Score(times, events).ConcordanceIndex(risk, tau), 12);
    }

    [Fact]
    public void AreaUnderCurve_WithATie_MatchesTheHandCalculation()
    {
        var risk = new[] { 4.0, 1, 3, 2 };

        Assert.Equal(0.5, Score(TiedTimes, TiedEvents, Before).AreaUnderCurve(risk, 2), 15);
        Assert.Equal(1.0 / 3, Score(TiedTimes, TiedEvents, At).AreaUnderCurve(risk, 2), 15);
        // Kaplan-Meier falls from 1 to 3/4 at 1 (AUC 1) and to 1/2 at 2, so both times count the same.
        Assert.Equal(0.75, Score(TiedTimes, TiedEvents, Before).MeanAreaUnderCurve(risk, new[] { 1.0, 2.0 }), 15);
        Assert.Equal(2.0 / 3, Score(TiedTimes, TiedEvents, At).MeanAreaUnderCurve(risk, new[] { 1.0, 2.0 }), 15);
        // No event since the time before: 1.5 changes nothing, and neither does a time before the first event.
        Assert.Equal(0.75, Score(TiedTimes, TiedEvents).MeanAreaUnderCurve(risk, new[] { 0.5, 1.0, 1.5, 2.0 }), 15);
        Assert.Equal(0.5, Score(TiedTimes, TiedEvents).MeanAreaUnderCurve(risk, new[] { 2.0 }), 15);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.5)]
    [InlineData(0.9)]
    public void PerfectRanking_ScoresOne_ReversedZero_EqualRisksOneHalf(double censoredShare)
    {
        var (times, events, _) = Simulated(150, censoredShare, 3);
        var scoring = Score(times, events);
        // A subject censored together with an event outlived it.
        double[] perfect = times.Select((t, i) => -t - (events[i] == 0 ? 0.5 : 0)).ToArray();
        double[] reversed = perfect.Select(r => -r).ToArray();
        var equal = new double[times.Length];
        double[] at = scoring.DefaultEvaluationTimes();

        Assert.Equal(1.0, scoring.ConcordanceIndex(perfect, null), 12);
        Assert.Equal(1.0, scoring.MeanAreaUnderCurve(perfect, at), 12);
        Assert.Equal(0.0, scoring.ConcordanceIndex(reversed, null), 12);
        Assert.Equal(0.0, scoring.MeanAreaUnderCurve(reversed, at), 12);
        Assert.Equal(0.5, scoring.ConcordanceIndex(equal, null), 12);
        Assert.Equal(0.5, scoring.MeanAreaUnderCurve(equal, at), 12);
    }

    [Fact]
    public void ZeroChanceOfObservation_IsAnErrorNotInfinity()
    {
        // The training data ends with a censoring at 2, so G is 0 from there on.
        var censoring = CensoringDistribution.Estimate(new[] { 1.0, 2.0 }, new[] { 1, 0 });
        var scoring = new SurvivalScoring(new[] { 1.0, 3, 4 }, new[] { 1, 1, 0 }, censoring, Before);
        var risk = new[] { 3.0, 2, 1 };

        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.BrierScores(new[] { 0.5, 0.5, 0.5 }, new[] { 3.5 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.ConcordanceIndex(risk, null));
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.AreaUnderCurve(risk, 3.5));
        Assert.Equal(1.0, scoring.ConcordanceIndex(risk, 3), 15);
        Assert.Equal(new[] { 1.0 }, scoring.DefaultEvaluationTimes());

        // An event together with the last censoring can still be seen: only 1/G(u) has no value there.
        var end = CensoringDistribution.Estimate(new[] { 1.0, 2, 2 }, new[] { 1, 1, 0 });
        Assert.Equal(1.0, end.ForEvent(2, Before), 15);
        Assert.Equal(0.0, end.ForEvent(2, At), 15);
    }

    [Fact]
    public void ScoresThatHaveNoValue_AreErrors()
    {
        var scoring = Score(new[] { 1.0, 2, 3 }, new[] { 0, 1, 0 });
        var risk = new[] { 1.0, 2, 3 };
        var half = new[] { 0.5, 0.5, 0.5 };

        // Beyond the follow-up, before the first event, without comparable pairs, with NaN.
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.BrierScores(half, new[] { 3.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.AreaUnderCurve(risk, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.AreaUnderCurve(risk, 1.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.MeanAreaUnderCurve(risk, new[] { 1.5 }));
        Assert.Throws<ArgumentException>(() => scoring.ConcordanceIndex(risk, 2));
        Assert.Throws<ArgumentException>(() => scoring.ConcordanceIndex(new[] { 1.0, double.NaN, 2 }, null));
        Assert.Throws<ArgumentException>(() => scoring.BrierScores(new[] { 0.5, double.NaN, 0.5 }, new[] { 2.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => scoring.BrierScores(half, new[] { -1.0 }));
        Assert.Throws<ArgumentException>(() => Score(new[] { 1.0, 2 }, new[] { 0, 0 }).DefaultEvaluationTimes());
        Assert.Throws<ArgumentOutOfRangeException>(() => Score(new[] { 0.0, 2 }, new[] { 1, 1 }));
        Assert.Throws<ArgumentException>(() => Score(Array.Empty<double>(), Array.Empty<int>()));
    }

    [Fact]
    public void Options_AreCheckedAndCopied()
    {
        var options = new SurvivalModelOptions
        {
            ScoringTimes = new[] { 1.0, 2.0 },
            ScoringTruncationTime = 5,
            CensoringWeightTies = At,
            Seed = 7
        };
        options.Validate();
        var copy = new SurvivalModelOptions(options);

        Assert.Equal(options.ScoringTimes, copy.ScoringTimes);
        Assert.NotSame(options.ScoringTimes, copy.ScoringTimes);
        Assert.Equal(5.0, copy.ScoringTruncationTime);
        Assert.Equal(At, copy.CensoringWeightTies);
        Assert.Equal(7, copy.Seed);
        Assert.Equal(Before, new SurvivalModelOptions().CensoringWeightTies);
        Assert.Throws<ArgumentException>(() => new SurvivalModelOptions { ScoringTimes = Array.Empty<double>() }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new SurvivalModelOptions { ScoringTimes = new[] { double.NaN } }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new SurvivalModelOptions { ScoringTruncationTime = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new SurvivalModelOptions { CensoringWeightTies = (CensoringWeightTies)9 }.Validate());
    }
}
