using System;
using System.Linq;
using AiDotNet.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>The log-rank splitting rule by hand and against the formula summed directly.</summary>
public class LogRankSplitRuleTests
{
    /// <summary>The statistic as the paper writes it, for the first <paramref name="left"/> rows on the left.</summary>
    private static double Direct(double[] times, int[] events, int left)
    {
        double difference = 0;
        double variance = 0;
        foreach (double t in times.Where((_, i) => events[i] != 0).Distinct())
        {
            double atRisk = times.Count(u => u >= t);
            double atRiskLeft = times.Take(left).Count(u => u >= t);
            double deaths = times.Where((u, i) => u == t && events[i] != 0).Count();
            double deathsLeft = times.Take(left).Where((u, i) => u == t && events[i] != 0).Count();
            difference += deathsLeft - atRiskLeft * deaths / atRisk;
            if (atRisk > 1)
            {
                variance += deaths * (atRiskLeft / atRisk) * (1 - atRiskLeft / atRisk) * (atRisk - deaths) / (atRisk - 1);
            }
        }

        return variance > 1e-9 ? Math.Abs(difference) / Math.Sqrt(variance) : 0;
    }

    private static LogRankSplit Found(LogRankSplit? split)
    {
        Assert.True(split.HasValue);
        return split.GetValueOrDefault();
    }

    [Fact]
    public void TwoGroups_MatchTheHandCalculation()
    {
        // Left: 1 - 2/4 at time 1 and 1 - 1/3 at time 2, together 7/6. Variance: 1/4 + 2/9 = 17/36.
        var split = Found(LogRankSplitRule.FindBest(
            new double[] { 0, 0, 1, 1 }, new double[] { 1, 2, 3, 4 }, new[] { 1, 1, 1, 1 }, 1));

        Assert.Equal(7 / Math.Sqrt(17), split.Statistic, 12);
        Assert.Equal(0.5, split.Threshold);
        Assert.Equal(0.0, split.LeftValue);
        Assert.Equal(2, split.LeftCount);
    }

    [Fact]
    public void Statistics_MatchR()
    {
        // R 4.6.2, survival 3.8.12: the square root of survdiff(Surv(t, e) ~ (a <= c))$chisq, by rows on the left.
        double[] times = { 5, 12, 5, 18, 9, 21, 9, 15, 11, 14 };
        int[] events = { 1, 0, 1, 1, 1, 0, 1, 0, 1, 1 };
        double[] values = { 45, 52, 38, 61, 47, 55, 41, 58, 49, 63 };
        double[] expected =
        {
            2, 1.9651166232931, 2.8709230411959, 3.121657983795, 3.1065340618026, 2.3763468097655, 0.90955103564333,
            0.20247069588935, 0.16242190082143
        };
        int[] order = Enumerable.Range(0, 10).OrderBy(i => values[i]).ToArray();
        double[] sortedTimes = order.Select(i => times[i]).ToArray();
        int[] sortedEvents = order.Select(i => events[i]).ToArray();

        for (int left = 1; left < 10; left++)
        {
            // Two groups leave one split only.
            double[] groups = Enumerable.Range(0, 10).Select(i => i < left ? 0.0 : 1.0).ToArray();
            Assert.Equal(expected[left - 1], Found(LogRankSplitRule.FindBest(groups, sortedTimes, sortedEvents, 1)).Statistic, 11);
        }

        var best = Found(LogRankSplitRule.FindBest(values.OrderBy(v => v).ToArray(), sortedTimes, sortedEvents, 1));
        Assert.Equal(4, best.LeftCount);
        Assert.Equal(48.0, best.Threshold);
    }

    [Theory]
    [InlineData(40, 1, 0.3, 1)]
    [InlineData(60, 5, 0.7, 2)]
    [InlineData(80, 10, 0.0, 3)]
    [InlineData(50, 25, 0.5, 4)]
    [InlineData(50, 1, 0.95, 5)]
    public void BestSplit_EqualsTheDirectSearch(int n, int minLeafSize, double censoredShare, int seed)
    {
        var random = new Random(seed);
        double[] values = Enumerable.Range(0, n).Select(_ => (double)random.Next(0, 25)).OrderBy(v => v).ToArray();
        double[] times = values.Select(v => Math.Ceiling(random.NextDouble() * (10 + v))).ToArray();
        int[] events = values.Select(_ => random.NextDouble() < censoredShare ? 0 : 1).ToArray();
        double best = 0;
        int bestLeft = 0;
        for (int left = minLeafSize; left <= n - minLeafSize; left++)
        {
            if (values[left - 1] == values[left]) continue;
            double statistic = Direct(times, events, left);
            if (statistic > best * (1 + 1e-9)) (best, bestLeft) = (statistic, left);
        }

        var split = LogRankSplitRule.FindBest(values, times, events, minLeafSize);

        if (bestLeft == 0)
        {
            Assert.False(split.HasValue);
            return;
        }

        var found = Found(split);
        Assert.Equal(bestLeft, found.LeftCount);
        Assert.Equal(best, found.Statistic, 9);
        Assert.Equal(0.5 * (values[bestLeft - 1] + values[bestLeft]), found.Threshold, 12);
    }

    [Fact]
    public void ManyRowsWithRepeats_EqualTheDirectFormula()
    {
        var random = new Random(9);
        int[] drawn = Enumerable.Range(0, 4000).Select(_ => random.Next(2500)).OrderBy(i => i).ToArray();
        double[] values = drawn.Select(i => (double)i).ToArray();
        double[] times = drawn.Select(i => 1.0 + (i * 7919L) % 2503 + (i > 1200 ? 400 : 0)).ToArray();
        int[] events = drawn.Select(i => i % 4 == 0 ? 0 : 1).ToArray();

        var split = Found(LogRankSplitRule.FindBest(values, times, events, 20));

        Assert.Equal(Direct(times, events, split.LeftCount), split.Statistic, 8);
        foreach (int other in new[] { split.LeftCount - 1, split.LeftCount + 1, 500, 2000, 3500 })
        {
            if (values[other - 1] != values[other])
            {
                Assert.True(Direct(times, events, other) <= split.Statistic * (1 + 1e-9));
            }
        }
    }

    [Fact]
    public void EqualStatistics_GiveTheLowestThreshold()
    {
        // The first and the last row have the same time, so either one against the other two is the same split.
        var split = Found(LogRankSplitRule.FindBest(
            new double[] { 0, 1, 2 }, new double[] { 1, 2, 1 }, new[] { 1, 1, 1 }, 1));

        Assert.Equal(1, split.LeftCount);
        Assert.Equal(0.5, split.Threshold);
    }

    [Fact]
    public void Threshold_StaysBelowTheRightValue()
    {
        const double left = 1.0;
        double right = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(left) + 1);

        var split = Found(LogRankSplitRule.FindBest(
            new[] { left, left, right, right }, new double[] { 1, 2, 3, 4 }, new[] { 1, 1, 1, 1 }, 1));

        Assert.True(split.Threshold >= left && split.Threshold < right);
    }

    [Fact]
    public void NoUsableSplit_GivesNull()
    {
        var times = new double[] { 1, 2, 3, 4 };
        var values = new double[] { 0, 1, 2, 3 };
        var events = new[] { 1, 1, 1, 1 };

        Assert.Null(LogRankSplitRule.FindBest(new double[] { 5, 5, 5, 5 }, times, events, 1));
        Assert.Null(LogRankSplitRule.FindBest(values, times, new[] { 0, 0, 0, 0 }, 1));
        Assert.Null(LogRankSplitRule.FindBest(values, times, events, 3));
        Assert.Null(LogRankSplitRule.FindBest(values, new double[] { 1, 1, 1, 1 }, events, 1));
        Assert.Null(LogRankSplitRule.FindBest(new[] { 1.0 }, new[] { 1.0 }, new[] { 1 }, 1));
        Assert.Throws<ArgumentException>(() => LogRankSplitRule.FindBest(values, new[] { 1.0 }, events, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => LogRankSplitRule.FindBest(values, times, events, 0));
    }
}
