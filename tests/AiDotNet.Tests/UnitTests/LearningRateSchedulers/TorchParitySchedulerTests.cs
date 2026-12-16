using System.Threading.Tasks;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.LearningRateSchedulers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LearningRateSchedulers;

/// <summary>
/// Issue #2921: ReduceOnPlateau cooldown, OneCycle phase ends and anneal strategy, and LinearWarmup.Reset() must
/// match torch.optim.lr_scheduler (values from torch's formulas, float64).
/// </summary>
public class TorchParitySchedulerTests
{
    [Fact(Timeout = 60000)]
    public async Task ReduceOnPlateau_RecordsBestDuringCooldown()
    {
        await Task.Yield();
        double[] metrics = { 10, 9, 20, 5, 6, 7, 8, 9 };
        var scheduler = new ReduceOnPlateauScheduler(1.0, factor: 0.5, patience: 0, threshold: 1e-4,
            thresholdMode: ReduceOnPlateauScheduler.ThresholdMode.Relative, cooldown: 3);
        var lrs = metrics.Select(m => scheduler.Step(m)).ToArray();

        // torch ReduceLROnPlateau
        Assert.Equal(new[] { 1, 1, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25 }, lrs);
        Assert.Equal(5.0, scheduler.BestValue);
    }

    private static List<double> RunOneCycle(OneCycleLRScheduler.AnnealingStrategy strategy)
    {
        var scheduler = new OneCycleLRScheduler(0.1, totalSteps: 100, annealStrategy: strategy);
        var values = new List<double> { scheduler.CurrentLearningRate };
        for (int i = 1; i < 100; i++)
        {
            values.Add(scheduler.Step());
        }

        return values;
    }

    [Theory(Timeout = 60000)]
    [InlineData(0, 0.004)]
    [InlineData(1, 0.004281378056590748)]
    [InlineData(10, 0.029516394846410082)]
    [InlineData(29, 0.1)]
    [InlineData(30, 0.09994965352845243)]
    [InlineData(60, 0.05892800902855288)]
    [InlineData(99, 4e-7)]
    public async Task OneCycle_Cosine_MatchesTorch(int step, double expected)
    {
        await Task.Yield();
        Assert.Equal(expected, RunOneCycle(OneCycleLRScheduler.AnnealingStrategy.Cosine)[step], 12);
    }

    [Theory(Timeout = 60000)]
    [InlineData(1, 0.007310344827586207)]
    [InlineData(10, 0.037103448275862067)]
    [InlineData(29, 0.1)]
    [InlineData(30, 0.09857143428571429)]
    [InlineData(60, 0.05571446285714286)]
    [InlineData(99, 4e-7)]
    public async Task OneCycle_Linear_MatchesTorch(int step, double expected)
    {
        await Task.Yield();
        Assert.Equal(expected, RunOneCycle(OneCycleLRScheduler.AnnealingStrategy.Linear)[step], 12);
    }

    [Fact(Timeout = 60000)]
    public async Task LinearWarmup_ResetWithoutWarmup_RestoresFirstRate()
    {
        await Task.Yield();
        var scheduler = new LinearWarmupScheduler(0.1, warmupSteps: 0, totalSteps: 100, warmupInitLr: 0.0,
            decayMode: LinearWarmupScheduler.DecayMode.Linear);
        double first = scheduler.CurrentLearningRate;
        scheduler.Step();
        scheduler.Reset();

        Assert.Equal(0.1, first, 12);
        Assert.Equal(first, scheduler.CurrentLearningRate, 12);
    }
}
