using System;
using System.Linq;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// #3095 / #3098 follow-ups: diffusers' <c>timestep_spacing</c>, <c>steps_offset</c>, <c>rescale_betas_zero_snr</c>,
/// CogVideoX's <c>snr_shift_scale</c> and FlowMatchEulerDiscreteScheduler's shifts. References are diffusers 0.43 with
/// every float32 cast in the scheduler module lifted to float64; the loop is out = 0.5 * scale_model_input(x) + 0.3 * e.
/// </summary>
public class CheckpointScheduleOptionsTests
{
    private static readonly double[] E = { 0.3, -0.2, 0.5, 0.1, -0.4, 0.2 };
    private static readonly double[] Start = { 0.5, 0.4, 0.1, -0.2, -0.5, -0.6 };

    private static double[] RunLoop(INoiseScheduler<double> scheduler, int steps)
    {
        scheduler.SetTimesteps(steps);
        var scaling = scheduler as INoiseSchedulerInputScaling<double>;
        double initialScale = scaling is not null ? scaling.InitialNoiseSigma : 1.0;
        var x = new Vector<double>(Start.Select(v => v * initialScale).ToArray());
        foreach (int t in scheduler.Timesteps)
        {
            var input = scaling is null ? x : scaling.ScaleModelInput(new Tensor<double>(new[] { 6 }, x), t).ToVector();
            var output = new Vector<double>(input.ToArray().Select((v, i) => (0.5 * v) + (0.3 * E[i])).ToArray());
            x = scheduler.Step(output, t, x, 0.0);
        }

        return x.ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static SchedulerConfig<double> CogVideoX(double snrShift) =>
        new(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, false, DiffusionPredictionType.VPrediction)
        {
            TimestepSpacing = TimestepSpacing.Trailing,
            RescaleBetasZeroSnr = true,
            SnrShiftScale = snrShift,
            SetAlphaToOne = true,
        };

    [Theory]
    [InlineData(1.0, 0.24101878275731575, new[] { 0.03896177835543105, 0.15931485104798537, -0.1203530726925543, -0.07965742552399269, -0.009837817363694573, -0.20984831558024158 })]
    [InlineData(3.0, 0.09532810086292638, new[] { -0.009068176505844822, 0.11377184870585126, -0.12284002521169607, -0.05688592435292563, 0.036574174212782806, -0.14315177535183893 })]
    public void CogVideoX_ZeroSnrTrailingDdim_MatchesDiffusers(double snrShift, double alphaCumprod500, double[] expected)
    {
        // CogVideoXDDIMScheduler (THUDM/CogVideoX-5b: snr_shift_scale 1.0; -2b: 3.0), 4 trailing steps, set_alpha_to_one True.
        var scheduler = new DDIMScheduler<double>(CogVideoX(snrShift));
        Assert.Equal(0.0, scheduler.GetAlphaCumulativeProduct(999));
        Assert.Equal(alphaCumprod500, scheduler.GetAlphaCumulativeProduct(500), 12);
        scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 999, 749, 499, 249 }, scheduler.Timesteps);
        AssertClose(expected, RunLoop(scheduler, 4), 1e-10);
    }

    [Fact]
    public void Kolors_EulerLeadingOffsetOne_MatchesDiffusers()
    {
        // Kwai-Kolors/Kolors-diffusers: EulerDiscreteScheduler, 1100 steps, scaled_linear to 0.014, leading, steps_offset 1.
        var scheduler = new EulerDiscreteScheduler<double>(
            new SchedulerConfig<double>(1100, 0.00085, 0.014, BetaSchedule.ScaledLinear)
            { TimestepSpacing = TimestepSpacing.Leading, StepsOffset = 1 });
        var actual = RunLoop(scheduler, 4);
        Assert.Equal(new[] { 826, 551, 276, 1 }, scheduler.Timesteps);
        AssertClose(new[] { 0.6955497194943806, 1.0281810943116845, -0.33263137481730404, -0.5140905471558422, -0.5883357834225215, -1.4350577053956681 },
            actual, 1e-10);
    }

    [Fact]
    public void Euler_FractionalLinspace_InterpolatesSigmasAsDiffusers()
    {
        // linspace(0, 999, 5) = 999, 749.25, 499.5, 249.75, 0: diffusers interpolates sigma at the fractional timesteps.
        var scheduler = new EulerDiscreteScheduler<double>(
            new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear) { TimestepSpacing = TimestepSpacing.Linspace });
        AssertClose(new[] { 1.189307859255796, 1.8384732945839926, -0.6491654353281965, -0.9192366472919963, -0.9877108121695787, -2.556112894789771 },
            RunLoop(scheduler, 5), 1e-10);
    }

    [Fact]
    public void PixArt_DpmSolverLinspace_MatchesDiffusers()
    {
        // PixArt-alpha: DPMSolverMultistepScheduler, linear 0.0001 to 0.02, linspace over N + 1 points.
        var scheduler = new DPMSolverMultistepScheduler<double>(
            new SchedulerConfig<double>(1000, 0.0001, 0.02, BetaSchedule.Linear) { TimestepSpacing = TimestepSpacing.Linspace });
        var actual = RunLoop(scheduler, 4);
        Assert.Equal(new[] { 999, 749, 500, 250 }, scheduler.Timesteps);
        AssertClose(new[] { 4.507617007674518, 7.2429017805594516, -2.7352847728849388, -3.6214508902797258, -3.6810696953063706, -10.037805358471033 },
            actual, 1e-10);
    }

    [Fact]
    public void LeadingGrids_MatchDiffusers()
    {
        var latte = new DDIMScheduler<double>(new SchedulerConfig<double>(1000, 0.0001, 0.02) { TimestepSpacing = TimestepSpacing.Leading });
        latte.SetTimesteps(7);
        Assert.Equal(new[] { 852, 710, 568, 426, 284, 142, 0 }, latte.Timesteps);

        var offset = new DDIMScheduler<double>(new SchedulerConfig<double>(1000, 0.0001, 0.02) { TimestepSpacing = TimestepSpacing.Leading, StepsOffset = 1 });
        offset.SetTimesteps(7);
        Assert.Equal(new[] { 853, 711, 569, 427, 285, 143, 1 }, offset.Timesteps);

        var dpm = new DPMSolverMultistepScheduler<double>(new SchedulerConfig<double>(1000, 0.0001, 0.02) { TimestepSpacing = TimestepSpacing.Leading, StepsOffset = 1 });
        dpm.SetTimesteps(7);
        Assert.Equal(new[] { 876, 751, 626, 501, 376, 251, 126 }, dpm.Timesteps);
    }

    [Fact]
    public void DefaultConfig_KeepsTheTrailingGrid()
    {
        var scheduler = new DDIMScheduler<double>(new SchedulerConfig<double>(1000, 0.0001, 0.02));
        scheduler.SetTimesteps(3);
        Assert.Equal(new[] { 999, 666, 332 }, scheduler.Timesteps);
    }

    /// <summary>Euler flow steps with velocity 1 from x = 0: after step k, x = sigma_k - 1.</summary>
    private static double[] FlowSigmas(FlowMatchingScheduler<double> scheduler, int steps)
    {
        scheduler.SetTimesteps(steps);
        var x = new Vector<double>(new[] { 0.0 });
        var sigmas = new double[steps + 1];
        sigmas[0] = 1.0;
        int k = 1;
        foreach (int t in scheduler.Timesteps)
        {
            x = scheduler.Step(new Vector<double>(new[] { 1.0 }), t, x, 0.0);
            sigmas[k++] = x[0] + 1.0;
        }

        return sigmas;
    }

    [Fact]
    public void HunyuanVideo_Shift7_MatchesDiffusers()
    {
        // HunyuanVideo pipeline sigmas linspace(1, 0, N + 1)[:-1], FlowMatchEulerDiscreteScheduler(shift = 7.0).
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift: 7.0);
        AssertClose(new[] { 1.0, 0.9655172413793103, 0.9130434782608696, 0.8235294117647058, 0.6363636363636364, 0.0 },
            FlowSigmas(scheduler, 5), 1e-12);
    }

    [Fact]
    public void SkyReelsV1_InheritsHunyuanVideoShift7()
    {
        // SkyReels-V1 (skyreelsinfer/skyreels_video_infer.py) loads its scheduler from hunyuanvideo-community/HunyuanVideo
        // and samples on linspace(1, 0, N + 1)[:-1]: the HunyuanVideo schedule.
        using var model = new AiDotNet.Diffusion.Video.SkyReelsV1Model<double>();
        var scheduler = Assert.IsType<FlowMatchingScheduler<double>>(model.Scheduler);
        Assert.Equal(7.0, scheduler.GetState()["shift"]);
        AssertClose(new[] { 1.0, 0.9655172413793103, 0.9130434782608696, 0.8235294117647058, 0.6363636363636364, 0.0 },
            FlowSigmas(scheduler, 5), 1e-12);
    }

    [Fact]
    public void LtxVideo_DynamicShiftWithTerminal_MatchesDiffusers()
    {
        // Lightricks/LTX-Video: use_dynamic_shifting, base 0.95 at 1024 tokens, max 2.05 at 4096, shift_terminal 0.1;
        // a 2048-token latent.
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, baseShift: 0.95, maxShift: 2.05, baseImageSequenceLength: 1024,
            maxImageSequenceLength: 4096, shiftTerminal: 0.1);
        ((IImageSequenceLengthAware)scheduler).SetImageSequenceLength(2048);
        AssertClose(new[] { 1.0, 0.8907634631267832, 0.7363024139957524, 0.5012008614197334, 0.1, 0.0 },
            FlowSigmas(scheduler, 5), 1e-12);
    }

    [Fact]
    public void AuraFlow_Shift173OnTheSchedulerGrid_MatchesDiffusers()
    {
        // fal/AuraFlow: shift 1.73; the pipeline calls set_timesteps(N) without sigmas.
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift: 1.73)
        {
            SigmaGrid = FlowMatchingSigmaGrid.SchedulerDefault,
        };
        AssertClose(new[] { 1.0, 0.8387612629857708, 0.6345018274542763, 0.36735335601207253, 0.0029869473127005198, 0.0 },
            FlowSigmas(scheduler, 5), 1e-12);
    }

    [Fact]
    public void CogView4_SquareRootLinearTimeShift_MatchesDiffusers()
    {
        // THUDM/CogView4-6B: mu = sqrt(n / 256) * 0.75 + 0.25, time_shift_type "linear", grid linspace(1000, 1, N) / 1000;
        // a 1024-token latent.
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, baseShift: 0.25, maxShift: 0.75, baseImageSequenceLength: 256,
            maxImageSequenceLength: 4096, dynamicShiftRule: FlowMatchingDynamicShiftRule.SquareRootLinearTimeShift)
        {
            SigmaGrid = FlowMatchingSigmaGrid.OneToOneOverTrainSteps,
        };
        ((IImageSequenceLengthAware)scheduler).SetImageSequenceLength(1024);
        AssertClose(new[] { 1.0, 0.8401791784985801, 0.6368263200945196, 0.36935135988216106, 0.0017486884836372721, 0.0 },
            FlowSigmas(scheduler, 5), 1e-12);
    }

    // The SD3 and FLUX references below come from diffusers' FlowMatchEulerDiscreteScheduler.set_timesteps and the
    // pipelines' grids, evaluated in float64 (diffusers rounds the grid to float32):
    //   SD3 (StableDiffusion3Pipeline passes no sigmas): sigma_min = 3 * 0.001 / (1 + 2 * 0.001),
    //     sigmas = linspace(1, sigma_min, N), then shift 3: sigmas = 3 s / (1 + 2 s).
    //   FLUX.1 (FluxPipeline): sigmas = linspace(1, 1 / N, N), mu = calculate_shift(n, 256, 4096, 0.5, 1.15)
    //     = 0.5 + (n - 256) * 0.65 / 3840, time_shift(mu, 1, s) = e^mu / (e^mu + 1 / s - 1).
    //   FLUX.2 (Flux2Pipeline): the same grid with mu = compute_empirical_mu(n, N).
    // Each timestep is the training timestep nearest its noise level, round(sigma * 999) (diffusers feeds sigma * 1000).

    [Fact]
    public void StableDiffusion3_Shift3OnTheSchedulerGrid_MatchesDiffusers()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift: 3.0)
        {
            SigmaGrid = FlowMatchingSigmaGrid.SchedulerDefault,
        };
        AssertClose(new[] { 1.0, 0.8576923076923076, 0.6021505376344086, 0.008928571428571334, 0.0 },
            FlowSigmas(scheduler, 4), 1e-12);
        Assert.Equal(new[] { 999, 857, 602, 9 }, scheduler.Timesteps);
    }

    [Fact]
    public void StableDiffusion3And35Models_UseTheSchedulerGridWithShift3()
    {
        foreach (var scheduler in new[]
        {
            new AiDotNet.Diffusion.TextToImage.StableDiffusion3Model<float>().Scheduler,
            new AiDotNet.Diffusion.TextToImage.StableDiffusion35Model<float>().Scheduler,
        })
        {
            var flow = Assert.IsType<FlowMatchingScheduler<float>>(scheduler);
            Assert.Equal(FlowMatchingSigmaGrid.SchedulerDefault, flow.SigmaGrid);
            Assert.Equal(3.0, flow.GetState()["shift"]);
            flow.SetTimesteps(4);
            Assert.Equal(new[] { 999, 857, 602, 9 }, flow.Timesteps);
        }
    }

    [Theory]
    [InlineData(1024, new[] { 1.0, 0.8492348306829303, 0.6524894621927445, 0.38494474881746926, 0.0 }, new[] { 999, 848, 652, 385 })]
    [InlineData(4096, new[] { 1.0, 0.9045307667386396, 0.7595109169491111, 0.5128441015091338, 0.0 }, new[] { 999, 904, 759, 512 })]
    public void Flux1_DynamicShift_MatchesDiffusers(int tokens, double[] expectedSigmas, int[] expectedTimesteps)
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, baseShift: 0.5, maxShift: 1.15, baseImageSequenceLength: 256,
            maxImageSequenceLength: 4096);
        Assert.Throws<InvalidOperationException>(() => scheduler.SetTimesteps(4));
        ((IImageSequenceLengthAware)scheduler).SetImageSequenceLength(tokens);
        AssertClose(expectedSigmas, FlowSigmas(scheduler, 4), 1e-12);
        Assert.Equal(expectedTimesteps, scheduler.Timesteps);
    }

    [Theory]
    [InlineData(1024, new[] { 1.0, 0.958085371628187, 0.8839818317017591, 0.7174965587003479, 0.0 }, new[] { 999, 957, 883, 717 })]
    [InlineData(6400, new[] { 1.0, 0.9333053041601133, 0.8234639489406904, 0.6085883728230915, 0.0 }, new[] { 999, 932, 823, 608 })]
    public void Flux2_EmpiricalMu_MatchesDiffusers(int tokens, double[] expectedSigmas, int[] expectedTimesteps)
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, dynamicShiftRule: FlowMatchingDynamicShiftRule.Flux2Empirical);
        ((IImageSequenceLengthAware)scheduler).SetImageSequenceLength(tokens);
        AssertClose(expectedSigmas, FlowSigmas(scheduler, 4), 1e-12);
        Assert.Equal(expectedTimesteps, scheduler.Timesteps);
    }

    [Fact]
    public void FluxModels_ShiftByTheTokenCountOfTheirPackedLatent()
    {
        // A 64x64 latent in 2x2 patches is 1024 tokens; 128x128 is 4096.
        var setTimesteps = typeof(AiDotNet.Diffusion.DiffusionModelBase<float>).GetMethod("SetSchedulerTimesteps",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(setTimesteps);
        var flux1 = new AiDotNet.Diffusion.TextToImage.Flux1Model<float>();
        setTimesteps!.Invoke(flux1, new object[] { 4, new[] { 1, 16, 64, 64 } });
        Assert.Equal(new[] { 999, 848, 652, 385 }, flux1.Scheduler.Timesteps);
        setTimesteps.Invoke(flux1, new object[] { 4, new[] { 1, 16, 128, 128 } });
        Assert.Equal(new[] { 999, 904, 759, 512 }, flux1.Scheduler.Timesteps);
        var flux2 = new AiDotNet.Diffusion.TextToImage.Flux2Model<float>();
        setTimesteps.Invoke(flux2, new object[] { 4, new[] { 1, 32, 64, 64 } });
        Assert.Equal(new[] { 999, 957, 883, 717 }, flux2.Scheduler.Timesteps);
    }

    [Theory]
    [InlineData(28, 3.0)]
    [InlineData(50, 3.0)]
    [InlineData(100, 7.0)]
    public void ShiftedTimesteps_StayWithinHalfATrainingStepOfTheirNoiseLevels(int steps, double shift)
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift: shift);
        var sigmas = FlowSigmas(scheduler, steps);
        for (int i = 0; i < steps; i++)
        {
            double t = 1.0 - ((double)i / steps);
            double level = shift * t / (1.0 + ((shift - 1.0) * t));
            Assert.Equal(level, sigmas[i], 12);
            Assert.True(Math.Abs(scheduler.Timesteps[i] - (level * 999.0)) <= 0.5 + 1e-9,
                $"Entry {i}: timestep {scheduler.Timesteps[i]} is not the training timestep nearest level {level:R}.");
        }
    }
}
