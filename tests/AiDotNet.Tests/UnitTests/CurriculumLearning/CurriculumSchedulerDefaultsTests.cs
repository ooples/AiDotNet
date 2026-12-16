using System.Threading.Tasks;
using System;
using System.Linq;
using AiDotNet.CurriculumLearning.Interfaces;
using AiDotNet.CurriculumLearning.Schedulers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.CurriculumLearning;

/// <summary>
/// Issue #2937 (curriculum part): schedulers built without fractions use the documented 0.1 -> 1.0 range (they used
/// to get 0 -> 0 and train on one sample every epoch), and the logarithmic self-paced weights follow Jiang et al.
/// 2014, v = log(loss + zeta) / log(zeta) with zeta = 1 - lambda, in [0, 1].
/// </summary>
public class CurriculumSchedulerDefaultsTests
{
    private static readonly int[] Sorted = Enumerable.Range(0, 100).ToArray();

    [Fact(Timeout = 60000)]
    public async Task DefaultFractions_StartAtTenPercent()
    {
        await Task.Yield();
        ICurriculumScheduler<double>[] schedulers =
        {
            new CompetenceBasedScheduler<double>(10, totalPhases: 5),
            new SelfPacedScheduler<double>(10),
            new LinearScheduler<double>(5),
            new ExponentialScheduler<double>(5),
        };

        foreach (var scheduler in schedulers)
        {
            Assert.Equal(0.1, scheduler.GetDataFraction(), 10);
            Assert.Equal(10, scheduler.GetCurrentIndices(Sorted, 100).Length);
        }

        // A uniform step schedule starts at its first step, 1/5 of the way from 0.1 to 1.0 (was 0 with no defaults).
        Assert.Equal(0.1 + 0.9 / 5, new StepScheduler<double>(10, 5).GetDataFraction(), 10);
    }

    [Fact(Timeout = 60000)]
    public async Task LogarithmicWeights_MatchJiangFormula()
    {
        await Task.Yield();
        var scheduler = new SelfPacedScheduler<double>(10, 0.5, 0.1, 10.0, SelfPaceRegularizer.Logarithmic);
        var (indices, weights) = scheduler.SelectSamplesWithWeights(new Vector<double>(new[] { 0.05, 0.25, 0.45, 1.0, 1.9, 3.0 }));

        Assert.Equal(new[] { 0, 1, 2 }, indices);
        double zeta = 0.5;
        double[] losses = { 0.05, 0.25, 0.45 };
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(Math.Log(losses[i] + zeta) / Math.Log(zeta), weights[i], 10);
        }

        Assert.Equal(0.862496476, weights[0], 6);
    }

    [Fact(Timeout = 60000)]
    public async Task LogarithmicWeights_StayInUnitInterval_WhenLambdaAboveOne()
    {
        await Task.Yield();
        var scheduler = new SelfPacedScheduler<double>(10, 2.0, 0.1, 10.0, SelfPaceRegularizer.Logarithmic);
        var (_, weights) = scheduler.SelectSamplesWithWeights(new Vector<double>(new[] { 0.05, 0.25, 0.45, 1.0, 1.9, 3.0 }));

        foreach (var w in weights)
        {
            Assert.InRange(w, 0.0, 1.0);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task ExplicitZeroMinimum_IsKept()
    {
        await Task.Yield();
        // null means the default; an explicit 0 means 0, with or without an explicit maximum
        Assert.Equal(0.0, new LinearScheduler<double>(10, minFraction: 0.0, maxFraction: 0.05).GetDataFraction(), 10);
        Assert.Equal(0.0, new LinearScheduler<double>(10, minFraction: 0.0).GetDataFraction(), 10);
        Assert.Equal(0.0, new CosineScheduler<double>(10, minFraction: 0.0).GetDataFraction(), 10);
    }

    [Fact(Timeout = 60000)]
    public async Task LogarithmicWeights_TinyLambda_ZeroLossKeepsFullWeight()
    {
        await Task.Yield();
        var scheduler = new SelfPacedScheduler<double>(10, 1e-17, 0.1, 10.0, SelfPaceRegularizer.Logarithmic);
        var (indices, weights) = scheduler.SelectSamplesWithWeights(new Vector<double>(new[] { 0.0, 5e-18, 1.0 }));

        Assert.Equal(new[] { 0, 1 }, indices);
        Assert.Equal(1.0, weights[0], 12);
        // log1p(l - lambda) / log1p(-lambda) ~ (lambda - l) / lambda = 0.5
        Assert.Equal(0.5, weights[1], 6);
    }
}
