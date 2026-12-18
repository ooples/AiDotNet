using System;
using System.Linq;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// <see cref="UniPCMultistepScheduler{T}"/> against diffusers 0.43's <c>UniPCMultistepScheduler</c> (bh2, predict_x0,
/// lower_order_final) with every float32 cast in the module lifted to float64. Six steps of out = 0.5 x + 0.3 e.
/// </summary>
public class UniPCMultistepSchedulerTests
{
    private static readonly double[] E = { 0.3, -0.2, 0.5, 0.1, -0.4, 0.2 };
    private static readonly double[] Start = { 0.5, 0.4, 0.1, -0.2, -0.5, -0.6 };

    private static double[] Run(UniPCMultistepScheduler<double> scheduler, int steps)
    {
        scheduler.SetTimesteps(steps);
        var x = new Vector<double>(Start);
        foreach (int t in scheduler.Timesteps)
        {
            var output = new Vector<double>(x.ToArray().Select((v, i) => (0.5 * v) + (0.3 * E[i])).ToArray());
            x = scheduler.Step(output, t, x, 0.0);
        }
        return x.ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-10 * Math.Max(1.0, Math.Abs(expected[i])),
                $"element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Fact]
    public void Wan_FlowPredictionOnShiftedFlowSigmas_MatchesDiffusers()
    {
        // Wan-AI/Wan2.1-T2V-1.3B-Diffusers: flow_prediction, use_flow_sigmas, flow_shift 3.0, solver_order 2, bh2.
        var scheduler = new UniPCMultistepScheduler<double>(
            new SchedulerConfig<double>(1000, 0.0001, 0.02, BetaSchedule.Linear, false, DiffusionPredictionType.VPrediction),
            solverOrder: 2, useFlowSigmas: true, flowShift: 3.0);
        var actual = Run(scheduler, 6);
        Assert.Equal(new[] { 999, 937, 857, 750, 600, 376 }, scheduler.Timesteps);
        AssertClose(new[] { 0.224188887280788, 0.28643071829208916, -0.0622418310113012, -0.14321535914604458, -0.19985261262909276, -0.40530980278643847 },
            actual);
    }

    [Theory]
    [InlineData(2, new[] { 0.9267761398732954, 1.381681417210257, -0.4549052773369616, -0.6908407086051285, -0.7812623886661091, -1.9270083746081992 })]
    [InlineData(3, new[] { 0.9373051561594952, 1.397405365620687, -0.46010020946119196, -0.6987026828103435, -0.7901321469110659, -1.9489350391826012 })]
    public void VpEpsilon_Linspace_MatchesDiffusers(int order, double[] expected)
    {
        var scheduler = new UniPCMultistepScheduler<double>(
            new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear) { TimestepSpacing = TimestepSpacing.Linspace },
            solverOrder: order);
        var actual = Run(scheduler, 6);
        Assert.Equal(new[] { 999, 832, 666, 500, 333, 166 }, scheduler.Timesteps);
        AssertClose(expected, actual);
    }

    [Fact]
    public void FlowSigmas_RequireVelocityPrediction()
    {
        Assert.Throws<ArgumentException>(() => new UniPCMultistepScheduler<double>(
            new SchedulerConfig<double>(1000, 0.0001, 0.02), useFlowSigmas: true));
    }

    private static readonly double[] Clean = { 0.25, -0.5, 0.75, 0.1, -0.3, 0.6 };

    private static UniPCMultistepScheduler<double> VpScheduler(int order = 2) => new(
        new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear) { TimestepSpacing = TimestepSpacing.Linspace },
        solverOrder: order);

    private static UniPCMultistepScheduler<double> WanScheduler() => new(
        new SchedulerConfig<double>(1000, 0.0001, 0.02, BetaSchedule.Linear, false, DiffusionPredictionType.VPrediction),
        solverOrder: 2, useFlowSigmas: true, flowShift: 3.0);

    [Theory]
    [InlineData(false, 4, 2)]
    [InlineData(false, 6, 3)]
    [InlineData(true, 4, 2)]
    [InlineData(true, 6, 1)]
    public void StrengthSelectedStart_FollowsTheStartTimestepsTrajectory(bool flow, int steps, int startStep)
    {
        // A video-to-video loop noises x_0 to Timesteps[k] and steps only the remaining suffix. A perfect model
        // (epsilon = noise, or flow velocity = noise - x_0) makes every UniPC update exact, so the loop ends on x_0.
        var scheduler = flow ? WanScheduler() : VpScheduler(3);
        scheduler.SetTimesteps(steps);
        var noise = new Vector<double>(E);
        var clean = new Vector<double>(Clean);
        var x = scheduler.AddNoise(clean, noise, scheduler.Timesteps[startStep]);
        var output = flow ? new Vector<double>(E.Select((e, i) => e - Clean[i]).ToArray()) : noise;
        foreach (int t in scheduler.Timesteps.Skip(startStep))
            x = scheduler.Step(output, t, x, 0.0);
        AssertClose(Clean, x.ToArray());
        if (!flow)
        {
            // The final step lands on sigma = 0; compare tightly rather than relying on the relative tolerance only.
            for (int i = 0; i < Clean.Length; i++)
                Assert.True(Math.Abs(Clean[i] - x[i]) <= 1e-9, $"element {i}");
        }
    }

    [Theory]
    [InlineData(false, 0)]
    [InlineData(false, 1)]
    [InlineData(false, 4)]
    [InlineData(true, 0)]
    [InlineData(true, 3)]
    public void LoadState_OnAFreshScheduler_ResumesTheTrajectory(bool flow, int checkpointStep)
    {
        var reference = flow ? WanScheduler() : VpScheduler(3);
        reference.SetTimesteps(6);
        var x = new Vector<double>(Start);
        Vector<double> Output(Vector<double> sample) => new(sample.ToArray().Select((v, i) => (0.5 * v) + (0.3 * E[i])).ToArray());

        var timesteps = reference.Timesteps.ToArray();
        for (int k = 0; k < checkpointStep; k++)
            x = reference.Step(Output(x), timesteps[k], x, 0.0);

        var restored = flow ? WanScheduler() : VpScheduler(3);
        restored.LoadState(reference.GetState());
        Assert.Equal(timesteps, restored.Timesteps);

        var expected = x;
        var actual = x;
        for (int k = checkpointStep; k < timesteps.Length; k++)
        {
            expected = reference.Step(Output(expected), timesteps[k], expected, 0.0);
            actual = restored.Step(Output(actual), timesteps[k], actual, 0.0);
        }
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }

    [Fact]
    public void LoadState_WithoutSigmas_RebuildsTheScheduleOfTheSavedTimesteps()
    {
        var reference = WanScheduler();
        reference.SetTimesteps(6);
        var state = reference.GetState();
        state.Remove("sigmas");
        var restored = WanScheduler();
        restored.LoadState(state);
        var a = new Vector<double>(Start);
        var b = new Vector<double>(Start);
        foreach (int t in reference.Timesteps)
        {
            a = reference.Step(new Vector<double>(E), t, a, 0.0);
            b = restored.Step(new Vector<double>(E), t, b, 0.0);
        }
        Assert.Equal(a.ToArray(), b.ToArray());
    }

    [Fact]
    public void LoadState_RejectsAHistoryThatDoesNotMatchTheCursor()
    {
        var scheduler = VpScheduler();
        scheduler.SetTimesteps(6);
        var state = scheduler.GetState();
        state["step_index"] = 3;
        state["lower_order_nums"] = 2;
        Assert.Throws<ArgumentException>(() => VpScheduler().LoadState(state));
    }
}
