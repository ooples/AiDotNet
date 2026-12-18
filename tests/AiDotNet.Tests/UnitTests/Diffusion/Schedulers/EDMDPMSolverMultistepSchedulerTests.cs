using System;
using System.Linq;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// <see cref="EDMDPMSolverMultistepScheduler{T}"/> against diffusers 0.43's <c>EDMDPMSolverMultistepScheduler</c> with
/// Playground v2.5's scheduler_config.json, float32 casts lifted to float64. The loop starts from x * init_noise_sigma
/// and feeds the denoiser 0.5 c_in x + 0.3 e.
/// </summary>
public class EDMDPMSolverMultistepSchedulerTests
{
    private static readonly double[] E = { 0.3, -0.2, 0.5, 0.1, -0.4, 0.2 };
    private static readonly double[] Start = { 0.5, 0.4, 0.1, -0.2, -0.5, -0.6 };

    private static EDMDPMSolverMultistepScheduler<double> Create() =>
        new(SchedulerConfig<double>.CreateStableDiffusion(), sigmaMin: 0.002, sigmaMax: 80.0, sigmaData: 0.5, rho: 7.0, solverOrder: 2);

    [Theory]
    [InlineData(6, new[] { 0.574305887801237, 0.3263194625781642, 0.2479864252230729, -0.1631597312890821, -0.6045616259064248, -0.5197349319724337 })]
    [InlineData(20, new[] { 0.6735436476261331, 0.3786793459184801, 0.29486430170765304, -0.18933967295924006, -0.7099426413039567, -0.6044180125555441 })]
    public void PlaygroundConfig_MatchesDiffusers(int steps, double[] expected)
    {
        var scheduler = Create();
        scheduler.SetTimesteps(steps);
        Assert.Equal(80.00624975587844, scheduler.InitialNoiseSigma, 12);
        var x = new Tensor<double>(new[] { 1, 6 }, new Vector<double>(Start.Select(v => v * scheduler.InitialNoiseSigma).ToArray()));
        foreach (int t in scheduler.Timesteps)
        {
            var scaled = scheduler.ScaleModelInput(x, t).ToVector().ToArray();
            var output = new Vector<double>(scaled.Select((v, i) => (0.5 * v) + (0.3 * E[i])).ToArray());
            x = new Tensor<double>(new[] { 1, 6 }, scheduler.Step(output, t, x.ToVector(), 0.0));
        }
        var actual = x.ToVector().ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-10, $"element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Fact]
    public void ModelTimestep_IsEdmCNoise()
    {
        // diffusers' timesteps are c_noise = ln(sigma) / 4: 1.0955066586684703 at sigma_max = 80.
        var scheduler = Create();
        scheduler.SetTimesteps(6);
        var continuous = Assert.IsAssignableFrom<IContinuousModelTimesteps>(scheduler);
        Assert.Equal(1.0955066586684703, continuous.ModelTimestep(scheduler.Timesteps[0]), 12);
    }

    [Fact]
    public void PlaygroundV25_DefaultsToTheEdmScheduler()
    {
        using var model = new PlaygroundV25Model<float>();
        var scheduler = Assert.IsType<EDMDPMSolverMultistepScheduler<float>>(model.Scheduler);
        var state = scheduler.GetState();
        Assert.Equal(0.002, state["sigma_min"]);
        Assert.Equal(80.0, state["sigma_max"]);
        Assert.Equal(0.5, state["sigma_data"]);
        Assert.Equal(7.0, state["rho"]);
        Assert.Equal(2, state["solver_order"]);
    }
}
