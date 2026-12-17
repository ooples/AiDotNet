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
}
