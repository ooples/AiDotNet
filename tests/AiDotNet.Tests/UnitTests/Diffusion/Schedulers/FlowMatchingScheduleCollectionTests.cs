using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion.Schedulers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// Regression tests for <see cref="FlowMatchingScheduler{T}.SetTimesteps"/>: the linearly spaced
/// flow-matching schedule it builds must actually be installed. It used to be computed and then
/// discarded in favour of the base integer-stride schedule, which stops far short of t = 0 whenever
/// the step count does not divide the training timesteps.
/// </summary>
public class FlowMatchingScheduleCollectionTests
{
    [Fact(Timeout = 60000)]
    public async Task SetTimesteps_NonDivisorStepCount_SpansTheWholeRangeDownToNearZero()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow());

        scheduler.SetTimesteps(600);
        var timesteps = scheduler.Timesteps;

        Assert.Equal(600, timesteps.Length);
        Assert.Equal(999, timesteps[0]);
        // Linear spacing of 999/600 ~= 1.665 ends at round(1.665) = 2. The base stride
        // (1000 / 600 = 1) stopped at 400, leaving a single 0.4-wide final Euler jump to t = 0.
        Assert.Equal(2, timesteps[timesteps.Length - 1]);
        for (int i = 1; i < timesteps.Length; i++)
            Assert.True(timesteps[i] < timesteps[i - 1], $"Schedule not strictly decreasing at index {i}.");

        await Task.CompletedTask;
    }

    [Fact(Timeout = 60000)]
    public async Task SetTimesteps_28Steps_UsesLinearSpacingNotIntegerStride()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow());

        scheduler.SetTimesteps(28);
        var timesteps = scheduler.Timesteps;

        Assert.Equal(28, timesteps.Length);
        Assert.Equal(999, timesteps[0]);
        // 999 - 27 * (999 / 28) = 35.68 -> 36. The base stride of 35 ended at 999 - 27 * 35 = 54.
        Assert.Equal(36, timesteps[timesteps.Length - 1]);

        await Task.CompletedTask;
    }

    [Fact(Timeout = 60000)]
    public async Task SetTimesteps_AllTrainingSteps_HasNoRepeatedTimestep()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow());

        scheduler.SetTimesteps(1000);
        var timesteps = scheduler.Timesteps;

        Assert.Equal(1000, timesteps.Length);
        Assert.Equal(999, timesteps[0]);
        Assert.Equal(0, timesteps[timesteps.Length - 1]);
        for (int i = 1; i < timesteps.Length; i++)
            Assert.True(timesteps[i] < timesteps[i - 1], $"Repeated or rising timestep at index {i}.");

        await Task.CompletedTask;
    }
    private static SchedulerConfig<double> SmallFlow(int trainTimesteps = 10) =>
        new(trainTimesteps, 0.0001, 0.02, AiDotNet.Enums.BetaSchedule.Linear, false,
            AiDotNet.Enums.DiffusionPredictionType.VPrediction);

    /// <summary>Euler-integrates a constant velocity of 1 from pure noise x = 1 through every scheduled step.</summary>
    private static double RunConstantVelocity(FlowMatchingScheduler<double> scheduler, double start, int skip = 0)
    {
        var x = new AiDotNet.Tensors.LinearAlgebra.Vector<double>(new[] { start });
        var v = new AiDotNet.Tensors.LinearAlgebra.Vector<double>(new[] { 1.0 });
        foreach (int t in scheduler.Timesteps.Skip(skip))
            x = scheduler.Step(v, t, x, 0.0);
        return x[0];
    }

    [Fact(Timeout = 60000)]
    public async Task ShiftBelowOne_FullResolution_KeepsEveryScheduleEntryAddressable()
    {
        // shift 0.5 crowds the tail toward t = 0: rounded IDs used to end [.., 1, 0, 0], so the first-match lookup
        // repeated the 0 interval and never took the terminal one.
        var scheduler = new FlowMatchingScheduler<double>(SmallFlow(), shift: 0.5);
        scheduler.SetTimesteps(10);

        Assert.Equal(10, scheduler.Timesteps.Distinct().Count());
        for (int i = 1; i < scheduler.Timesteps.Length; i++)
            Assert.True(scheduler.Timesteps[i] < scheduler.Timesteps[i - 1], $"Not strictly decreasing at {i}.");
        // x_t = (1 - t) * 0 + t * 1 with v = noise - x0 = 1 reaches x0 = 0 exactly when every interval is taken once.
        Assert.Equal(0.0, RunConstantVelocity(scheduler, 1.0), 12);

        await Task.CompletedTask;
    }

    [Theory(Timeout = 60000)]
    [InlineData(1)]
    [InlineData(4)]
    public async Task TerminalShift_StaysFiniteAndReachesClean(int steps)
    {
        var scheduler = new FlowMatchingScheduler<double>(SmallFlow(1000), shift: 3.0, shiftTerminal: 0.1);
        scheduler.SetTimesteps(steps);

        // One step used to stretch with scale 0 (0 / 0 = NaN).
        Assert.Equal(0.0, RunConstantVelocity(scheduler, 1.0), 12);

        await Task.CompletedTask;
    }

    [Fact(Timeout = 60000)]
    public async Task TerminalShift_LtxDefaultTokenCount_StaysFinite()
    {
        // LTX-Video's defaults (dynamic shift, base 0.95 at 1024, max 2.05 at 4096, terminal 0.1) at 121 frames of
        // 64x64 latents: mu ~ 178, where every shifted t rounds to 1 and 1 - t used to cancel to 0.
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, baseShift: 0.95, maxShift: 2.05, baseImageSequenceLength: 1024,
            maxImageSequenceLength: 4096, shiftTerminal: 0.1);
        ((IImageSequenceLengthAware)scheduler).SetImageSequenceLength(495616);
        scheduler.SetTimesteps(50);

        double result = RunConstantVelocity(scheduler, 1.0);
        Assert.False(double.IsNaN(result) || double.IsInfinity(result));
        Assert.Equal(0.0, result, 10);

        await Task.CompletedTask;
    }

    [Fact(Timeout = 60000)]
    public async Task ShiftedSchedule_ImageToImageStart_UsesTheExactScheduleTime()
    {
        // T = 10, 5 steps, shift 7: schedule index 2 has exact time 21/23 but ID 7, whose training-table time is 7/9.
        var scheduler = new FlowMatchingScheduler<double>(SmallFlow(), shift: 7.0);
        scheduler.SetTimesteps(5);
        int start = scheduler.Timesteps[2];

        var clean = new AiDotNet.Tensors.LinearAlgebra.Vector<double>(new[] { 0.0 });
        var noise = new AiDotNet.Tensors.LinearAlgebra.Vector<double>(new[] { 1.0 });
        var noisy = scheduler.AddNoiseOnSchedule(clean, noise, start);
        Assert.Equal(21.0 / 23.0, noisy[0], 12);
        Assert.Equal(0.0, RunConstantVelocity(scheduler, noisy[0], skip: 2), 12);

        // Training-time noising stays on the training table.
        Assert.Equal((double)start / 9, scheduler.AddNoise(clean, noise, start)[0], 12);

        await Task.CompletedTask;
    }

    [Fact(Timeout = 60000)]
    public async Task ShiftedSchedule_LoadState_RestoresTheExactScheduleWithItsTimesteps()
    {
        var source = new FlowMatchingScheduler<double>(SmallFlow(1000), shift: 3.0);
        source.SetTimesteps(5);
        var state = source.GetState();
        double expected = RunConstantVelocity(source, 1.0);

        // Loaded into a scheduler that previously held a shorter exact schedule (it used to index past its end).
        var target = new FlowMatchingScheduler<double>(SmallFlow(1000), shift: 3.0);
        target.SetTimesteps(2);
        target.LoadState(state);

        Assert.Equal(source.Timesteps, target.Timesteps);
        Assert.Equal(expected, RunConstantVelocity(target, 1.0), 12);
        Assert.Equal(0.0, RunConstantVelocity(target, 1.0), 12);

        var mismatched = new System.Collections.Generic.Dictionary<string, object>(state)
        {
            ["schedule_times"] = new[] { 1.0, 0.0 },
        };
        Assert.Throws<System.ArgumentException>(() => target.LoadState(mismatched));
        Assert.Equal(source.Timesteps, target.Timesteps);

        await Task.CompletedTask;
    }
}
