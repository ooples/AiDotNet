using System;
using System.Collections.Generic;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// A shifted flow-matching schedule: timestep IDs stay on their own noise levels (so neighbouring entries may share an
/// ID), Step tells repeated IDs apart by position, and the exact noise levels survive GetState/LoadState.
/// Expected values are exact: with a constant velocity v the Euler steps telescope to x_end = x_0 - v * t_0, where
/// t_0 = 1 is the first shifted level.
/// </summary>
public class FlowMatchingShiftedScheduleEntryTests
{
    private static FlowMatchingScheduler<double> Scheduler(int trainTimesteps, double shift) =>
        new FlowMatchingScheduler<double>(
            new SchedulerConfig<double>(trainTimesteps, 0.0001, 0.02, BetaSchedule.Linear, clipSample: false,
                predictionType: DiffusionPredictionType.VPrediction),
            shift: shift);

    private static double[] Run(FlowMatchingScheduler<double> scheduler, double start, double velocity)
    {
        var sample = new Vector<double>(new[] { start });
        foreach (int t in scheduler.Timesteps)
            sample = scheduler.Step(new Vector<double>(new[] { velocity }), t, sample, 0.0);
        return sample.ToArray();
    }

    [Fact]
    public void Repeated_timestep_ids_each_integrate_their_own_interval()
    {
        // Eight training timesteps, eight steps, shift 0.5: levels k/7 -> (k/7) / (2 - k/7); the entries for k = 2 and
        // k = 1 (levels 1/6 and 1/13) both round to ID 1.
        var scheduler = Scheduler(8, 0.5);
        scheduler.SetTimesteps(8);
        Assert.Equal(new[] { 7, 5, 4, 3, 2, 1, 1, 0 }, scheduler.Timesteps);

        // x_end = 1 - 1 * (1 - 0) = 0. Looking each step up by its first matching ID integrated one interval twice.
        Assert.Equal(0.0, Run(scheduler, 1.0, 1.0)[0], 12);

        // A second pass over the same schedule (no new SetTimesteps) integrates the same way.
        Assert.Equal(0.0, Run(scheduler, 1.0, 1.0)[0], 12);
    }

    [Fact]
    public void Timestep_ids_stay_within_half_a_training_step_of_their_noise_levels()
    {
        // 1000 steps at shift 3: forcing the IDs strictly decreasing put them back on 999..0, far from the levels.
        var scheduler = Scheduler(1000, 3.0);
        scheduler.SetTimesteps(1000);
        var times = (double[])scheduler.GetState()["schedule_times"];
        Assert.Equal(scheduler.Timesteps.Length + 1, times.Length);
        for (int i = 0; i < scheduler.Timesteps.Length; i++)
            Assert.True(Math.Abs(scheduler.Timesteps[i] / 999.0 - times[i]) <= 0.5 / 999.0 + 1e-12,
                $"Entry {i}: timestep {scheduler.Timesteps[i]} is not the training timestep nearest level {times[i]}.");

        Assert.Equal(0.0, Run(scheduler, 1.0, 1.0)[0], 9);
    }

    [Fact]
    public void Load_state_restores_the_shifted_levels_with_the_timesteps()
    {
        var source = Scheduler(1000, 3.0);
        source.SetTimesteps(4);

        // A receiver that held a two-step schedule, and a fresh one, both step exactly as the source.
        var stale = Scheduler(1000, 3.0);
        stale.SetTimesteps(2);
        stale.LoadState(source.GetState());
        var fresh = Scheduler(1000, 3.0);
        fresh.LoadState(source.GetState());

        Assert.Equal(source.Timesteps, stale.Timesteps);
        Assert.Equal(source.Timesteps, fresh.Timesteps);
        var expected = Run(source, 1.3, 0.4);
        Assert.Equal(expected, Run(stale, 1.3, 0.4));
        Assert.Equal(expected, Run(fresh, 1.3, 0.4));

        // An unshifted checkpoint clears the levels the receiver held for its own shifted schedule.
        var unshifted = Scheduler(1000, 1.0);
        unshifted.SetTimesteps(4);
        stale.LoadState(unshifted.GetState());
        Assert.Equal(Run(unshifted, 1.3, 0.4), Run(stale, 1.3, 0.4));

        // Levels that do not match the timesteps are refused.
        var bad = new Dictionary<string, object>(source.GetState()) { ["schedule_times"] = new[] { 1.0, 0.0 } };
        Assert.Throws<ArgumentException>(() => fresh.LoadState(bad));
    }
}
