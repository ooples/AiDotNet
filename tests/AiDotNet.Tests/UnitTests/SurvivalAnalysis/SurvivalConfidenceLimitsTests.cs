using System;
using AiDotNet.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>The log-log limits of the Kaplan-Meier curve against R 4.6.2, survival 3.8.12.</summary>
public class SurvivalConfidenceLimitsTests
{
    [Fact]
    public void LogLog_MatchesR()
    {
        var counts = SurvivalCounts.Count(
            new double[] { 1, 2, 2, 3, 4, 4, 4, 5, 6, 7 }, new[] { 1, 1, 0, 1, 1, 1, 0, 0, 1, 1 });
        double[] survival = counts.EventSurvival();
        var expected = new[]
        {
            (Time: 1.0, Lower: 0.57914092514, Upper: 0.97988171864),
            (2, 0.48883022797, 0.93279612507),
            (3, 0.37213492405, 0.86588151921),
            (4, 0.18632742984, 0.69443590049),
            (6, 0.02787610814, 0.54418489916)
        };

        double greenwood = 0;
        int next = 0;
        for (int k = 0; k < counts.Times.Length && next < expected.Length; k++)
        {
            double atRisk = counts.AtRisk[k];
            greenwood += counts.Events[k] / (atRisk * (atRisk - counts.Events[k]));
            if (counts.Times[k] != expected[next].Time) continue;
            var (lower, upper) = SurvivalConfidenceLimits.LogLog(survival[k], greenwood, 0.9);
            Assert.Equal(expected[next].Lower, lower, 1e-11);
            Assert.Equal(expected[next].Upper, upper, 1e-11);
            next++;
        }

        Assert.Equal(expected.Length, next);
        Assert.Equal(0.0, survival[survival.Length - 1], 15);
    }

    [Fact]
    public void LogLog_StaysAroundTheCurveAndInsideZeroToOne()
    {
        foreach (double survival in new[] { 0.001, 0.3, 0.999 })
        {
            var (lower, upper) = SurvivalConfidenceLimits.LogLog(survival, 0.5, 0.95);
            Assert.InRange(lower, 0, survival);
            Assert.InRange(upper, survival, 1);
            var exact = SurvivalConfidenceLimits.LogLog(survival, 0, 0.95);
            Assert.Equal(survival, exact.Lower, 14);
            Assert.Equal(survival, exact.Upper, 14);
        }
    }

    [Theory]
    [InlineData(0, 0.1, 0.9)]
    [InlineData(1, 0.1, 0.9)]
    [InlineData(double.NaN, 0.1, 0.9)]
    [InlineData(0.5, -0.1, 0.9)]
    [InlineData(0.5, double.PositiveInfinity, 0.9)]
    [InlineData(0.5, 0.1, 1)]
    public void LogLog_RejectsValuesWithoutLimits(double survival, double variance, double level) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => SurvivalConfidenceLimits.LogLog(survival, variance, level));
}
