using System;
using System.Linq;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// Issue #3094: DPM++ 2M (SDE), DPM-Solver-v3, consistency-model and discretized rectified-flow steps. Each loop runs
/// five trailing steps of the analytic model out = 0.5 * scale_model_input(x) + 0.3 * e over six elements with
/// Stable Diffusion's scaled-linear betas. The references are diffusers 0.43's
/// <c>DPMSolverMultistepScheduler</c> (timestep_spacing="trailing", float64 betas and sigmas, its float32 step upcast
/// lifted to float64) on the variance-preserving sample; at sigma = 0 that sample equals the sigma-space one.
/// </summary>
public class SchedulerCorrectness3094Tests
{
    private static readonly double[] E = { 0.3, -0.2, 0.5, 0.1, -0.4, 0.2 };
    private static readonly double[] Start = { 0.5, 0.4, 0.1, -0.2, -0.5, -0.6 };

    private static SchedulerConfig<double> Config(DiffusionPredictionType predictionType = DiffusionPredictionType.Epsilon) =>
        new(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, false, predictionType);

    /// <summary>The noise of step k: sin(0.3 + 0.7548776662466927 (6k + i)).</summary>
    private static Vector<double> StepNoise(int k) =>
        new(Enumerable.Range(0, 6).Select(i => Math.Sin(0.3 + 0.7548776662466927 * ((6 * k) + i))).ToArray());

    private static double[] RunLoop(INoiseScheduler<double> scheduler, double eta, bool scaleInitialNoise)
    {
        scheduler.SetTimesteps(5);
        var scaling = scheduler as INoiseSchedulerInputScaling<double>;
        double initialScale = scaleInitialNoise && scaling is not null ? scaling.InitialNoiseSigma : 1.0;
        var x = new Vector<double>(Start.Select(v => v * initialScale).ToArray());
        int k = 0;
        foreach (int t in scheduler.Timesteps)
        {
            var input = scaling is null ? x : scaling.ScaleModelInput(new Tensor<double>(new[] { 6 }, x), t).ToVector();
            var output = new Vector<double>(input.ToArray().Select((v, i) => (0.5 * v) + (0.3 * E[i])).ToArray());
            x = scheduler.Step(output, t, x, eta, StepNoise(k));
            k++;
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

    // Item 1: eta = 0 is DPM-Solver++(2M) (midpoint, r = h_{n-1} / h_n), not the equal-step Adams-Bashforth update.
    [Fact]
    public void DPMSolverSDE_EtaZero_MatchesDiffusersDpmSolverPlusPlus2M()
    {
        var actual = RunLoop(new DPMSolverSDEScheduler<double>(Config(), seed: 1), 0.0, scaleInitialNoise: true);

        AssertClose(new[]
        {
            0.9661943393613192, 1.4584618633838047, -0.4922675240224851,
            -0.7292309316919023, -0.8103974321125125, -2.0318958878269013,
        }, actual, 1e-10);
    }

    // Item 2: eta = 1 is diffusers' sde-dpmsolver++ (2M SDE): the deterministic part steps to the reduced noise level.
    [Fact]
    public void DPMSolverSDE_EtaOne_MatchesDiffusersSdeDpmSolverPlusPlus()
    {
        var actual = RunLoop(new DPMSolverSDEScheduler<double>(Config(), seed: 1), 1.0, scaleInitialNoise: true);

        AssertClose(new[]
        {
            -0.18655340953710264, 0.8189499951676444, -0.17812980069913117,
            0.1592152310329775, 0.38670480775531785, -0.926001648005271,
        }, actual, 1e-10);
    }

    // Item 2: one SDE step from sigma_s to sigma_t keeps the marginal variance at sigma_t^2 (it added sigma_t^2 on top).
    [Fact]
    public void DPMSolverSDE_EtaOne_NoiseRestoresTheNextSigmaOnly()
    {
        var scheduler = new DPMSolverSDEScheduler<double>(Config(), seed: 1);
        scheduler.SetTimesteps(5);
        double a999 = scheduler.GetAlphaCumulativeProduct(999);
        double a799 = scheduler.GetAlphaCumulativeProduct(799);
        double sigma = Math.Sqrt((1 - a999) / a999);
        double sigmaNext = Math.Sqrt((1 - a799) / a799);

        // A sample-predicting model that returns 0: x_next = (sigma_t / sigma_s) e^{-h} x + sigma_t sqrt(1 - e^{-2h}) z.
        var config = Config(DiffusionPredictionType.Sample);
        var sampleScheduler = new DPMSolverSDEScheduler<double>(config, seed: 1);
        sampleScheduler.SetTimesteps(5);
        var x = new Vector<double>(new[] { 1.0, 0.0 });
        var z = new Vector<double>(new[] { 0.0, 1.0 });
        var next = sampleScheduler.Step(new Vector<double>(2), 999, x, 1.0, z).ToArray();

        double h = Math.Log(sigma / sigmaNext);
        Assert.Equal(sigmaNext / sigma * Math.Exp(-h), next[0], 12);
        Assert.Equal(sigmaNext * Math.Sqrt(1 - Math.Exp(-2 * h)), next[1], 12);
        // Variance of sigma * z after the step: (sigmaNext e^{-h})^2 + sigmaNext^2 (1 - e^{-2h}) = sigmaNext^2.
        double variance = Math.Pow(sigma * next[0], 2) + Math.Pow(next[1], 2);
        Assert.Equal(sigmaNext * sigmaNext, variance, 9);
    }

    // Item 3: DPM-Solver-v3 without empirical model statistics is DPM-Solver++ multistep on the VP path.
    [Fact]
    public void DPMSolverV3_MatchesDiffusersDpmSolverPlusPlusOrder3()
    {
        var actual = RunLoop(new DPMSolverV3Scheduler<double>(Config(), solverOrder: 3), 0.0, scaleInitialNoise: false);

        AssertClose(new[]
        {
            0.973876730616023, 1.4662545285087236, -0.49237779789270114,
            -0.7331272642543618, -0.8177055615214986, -2.0432106236685623,
        }, actual, 1e-10);
    }

    // Item 4: Algorithm 1 of Song et al. (2023) re-noises with sqrt(tau_{n+1}^2 - eps^2) and starts at sigma_max.
    [Fact]
    public void ConsistencyModel_RenoisesWithSigmaMinRemovedAndStartsAtSigmaMax()
    {
        var scheduler = new ConsistencyModelScheduler<double>(Config(DiffusionPredictionType.Sample), seed: 3);
        scheduler.SetTimesteps(3);

        var scaling = Assert.IsAssignableFrom<INoiseSchedulerInputScaling<double>>(scheduler);
        Assert.Equal(80.0, scaling.InitialNoiseSigma, 12);

        // Geometric sigmas 80, sqrt(80 * 0.002) = 0.4, 0.002.
        var f = new Vector<double>(new[] { 0.25, -0.5 });
        var z = new Vector<double>(new[] { 1.0, -2.0 });
        var next = scheduler.Step(f, scheduler.Timesteps[0], new Vector<double>(2), 0.0, z).ToArray();

        double scale = Math.Sqrt((0.4 * 0.4) - (0.002 * 0.002));
        Assert.Equal(0.25 + scale, next[0], 12);
        Assert.Equal(-0.5 - (2 * scale), next[1], 12);
    }

    // Item 5: the discretized rectified flow steps over the gap to the next scheduled flow time t = timestep / 999,
    // as the other flow schedulers do (FlowStepSize), not a fixed 1 / N on timestep / 1000.
    [Fact]
    public void DiscretizedRF_StepsToTheNextScheduledFlowTime()
    {
        var config = new SchedulerConfig<double>(1000, 0.0001, 0.02, BetaSchedule.Linear, false, DiffusionPredictionType.VPrediction);
        var scheduler = new DiscretizedRFScheduler<double>(config);
        scheduler.SetTimesteps(5);
        Assert.Equal(new[] { 999, 799, 599, 399, 199 }, scheduler.Timesteps);

        // x = 1 - t with velocity -1 stays on the flow at every scheduled time: x(t_next) = 1 - t_next.
        var velocity = new Vector<double>(new[] { -1.0 });
        var x = new Vector<double>(new[] { 0.0 });
        var times = scheduler.Timesteps;
        for (int i = 0; i < times.Length; i++)
        {
            x = scheduler.Step(velocity, times[i], x, 0.0);
            double tNext = i + 1 < times.Length ? times[i + 1] / 999.0 : 0.0;
            Assert.Equal(1.0 - tNext, x[0], 12);
        }
    }
    [Fact]
    public void ZeroTerminalSnr_WithEpsilonPrediction_IsRejectedForDdimAndDdpm()
    {
        var epsilon = new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, false,
            DiffusionPredictionType.Epsilon) { RescaleBetasZeroSnr = true };
        Assert.Throws<ArgumentException>(() => new DDIMScheduler<double>(epsilon));
        Assert.Throws<ArgumentException>(() => new DDPMScheduler<double>(epsilon));

        foreach (var prediction in new[] { DiffusionPredictionType.VPrediction, DiffusionPredictionType.Sample })
        {
            var valid = new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, false, prediction)
            { RescaleBetasZeroSnr = true };
            Assert.Equal(0.0, new DDIMScheduler<double>(valid).GetAlphaCumulativeProduct(999));
        }

        // Schedulers that clamp the terminal alpha_cumprod away from zero still accept epsilon prediction.
        Assert.NotEqual(0.0, new EulerDiscreteScheduler<double>(epsilon).GetAlphaCumulativeProduct(999));
    }

    [Theory]
    [InlineData(TimestepSpacing.Leading, 0)]
    [InlineData(TimestepSpacing.Leading, 1)]
    [InlineData(TimestepSpacing.Linspace, 0)]
    public void ExtraStepGrid_AtFullResolution_UsesEveryTrainingTimestepOnce(TimestepSpacing spacing, int offset)
    {
        var config = new SchedulerConfig<double>(10, 0.00085, 0.012, BetaSchedule.ScaledLinear)
        { TimestepSpacing = spacing, StepsOffset = offset };
        INoiseScheduler<double>[] schedulers =
        {
            new DPMSolverMultistepScheduler<double>(config),
            new DEISMultistepScheduler<double>(config),
            new UniPCMultistepScheduler<double>(config),
            new SASolverScheduler<double>(config),
        };
        foreach (var scheduler in schedulers)
        {
            scheduler.SetTimesteps(10);
            Assert.Equal(Enumerable.Range(0, 10).Reverse().ToArray(), scheduler.Timesteps);
        }

        // Ordinary extra-step grids are unchanged (diffusers: leading 10 // 5 = 2 -> [8, 6, 4, 2]).
        var ordinary = new DPMSolverMultistepScheduler<double>(
            new SchedulerConfig<double>(10, 0.00085, 0.012, BetaSchedule.ScaledLinear) { TimestepSpacing = TimestepSpacing.Leading });
        ordinary.SetTimesteps(4);
        Assert.Equal(new[] { 8, 6, 4, 2 }, ordinary.Timesteps);
    }

    [Fact]
    public void EulerFractionalLinspace_ImageToImageStart_UsesTheInterpolatedSigma()
    {
        var linspace = new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear)
        { TimestepSpacing = TimestepSpacing.Linspace };
        foreach (var scheduler in new NoiseSchedulerBase<double>[]
                 {
                     new EulerDiscreteScheduler<double>(linspace), new EulerAncestralDiscreteScheduler<double>(linspace),
                 })
        {
            // Five linspace steps: 999, 749.25, 499.5, 249.75, 0 exposed as 999, 749, 500, 250, 0.
            scheduler.SetTimesteps(5);
            int start = scheduler.Timesteps[1];
            Assert.Equal(749, start);

            double a749 = scheduler.GetAlphaCumulativeProduct(749), a750 = scheduler.GetAlphaCumulativeProduct(750);
            double s749 = Math.Sqrt((1 - a749) / a749), s750 = Math.Sqrt((1 - a750) / a750);
            double interpolated = s749 + (0.25 * (s750 - s749));

            var clean = new Vector<double>(new[] { 0.5 });
            var noise = new Vector<double>(new[] { 1.0 });
            Assert.Equal(0.5 + interpolated, scheduler.AddNoiseOnSchedule(clean, noise, start)[0], 12);

            // Training-time noising stays on the integer table.
            Assert.Equal(Math.Sqrt(a749) * 0.5 + Math.Sqrt(1 - a749), scheduler.AddNoise(clean, noise, start)[0], 12);
        }
    }

    // The forward process of the consistency sampler uses the sigma Step uses, so a forward-noised start converted to
    // sampling coordinates (x / sqrt(alpha_cumprod)) is x_0 + sigma n, and an exact epsilon recovers x_0.
    [Theory]
    [InlineData(1, 0)]
    [InlineData(3, 1)]
    [InlineData(4, 2)]
    public void ConsistencyModel_ForwardNoiseUsesTheSamplingSigma(int steps, int startStep)
    {
        var config = new SchedulerConfig<double>(2, 0.1, 0.1, BetaSchedule.Linear);
        var scheduler = new ConsistencyModelScheduler<double>(steps == 1 ? config : Config(), seed: 3);
        scheduler.SetTimesteps(steps);
        int t = scheduler.Timesteps[startStep];
        double sigma = steps == 1 ? 80.0 : Math.Exp(Math.Log(80.0) + ((double)startStep / (steps - 1) * (Math.Log(0.002) - Math.Log(80.0))));

        var clean = new Vector<double>(new[] { 0.0, 0.5, -0.25 });
        var noise = new Vector<double>(new[] { 1.0, -0.5, 2.0 });
        Assert.Equal(1.0 / (1.0 + (sigma * sigma)), scheduler.GetAlphaCumulativeProduct(t), 12);
        var vp = scheduler.AddNoise(clean, noise, t);
        double sqrtAlpha = Math.Sqrt(scheduler.GetAlphaCumulativeProduct(t));
        var start = new Vector<double>(vp.ToArray().Select(v => v / sqrtAlpha).ToArray());
        for (int i = 0; i < clean.Length; i++)
            Assert.Equal(clean[i] + (sigma * noise[i]), start[i], 9);

        // Epsilon prediction: x_0 = x - sigma eps. On the last step the clean estimate is returned as is; otherwise
        // the re-noise is zero noise here, leaving x_0 exactly.
        var next = scheduler.Step(noise, t, start, 0.0, new Vector<double>(clean.Length));
        for (int i = 0; i < clean.Length; i++)
            Assert.Equal(clean[i], next[i], 9);
    }

    // DPM-Solver-v3 delegates to DPM-Solver++ multistep, so it must expose that solver's N + 1 point grid.
    [Theory]
    [InlineData(TimestepSpacing.Linspace)]
    [InlineData(TimestepSpacing.Leading)]
    [InlineData(TimestepSpacing.Trailing)]
    public void DPMSolverV3_ExposesTheWrappedSolversTimestepGrid(TimestepSpacing spacing)
    {
        var config = new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear) { TimestepSpacing = spacing };
        var v3 = new DPMSolverV3Scheduler<double>(config);
        var solver = new DPMSolverMultistepScheduler<double>(config, 3);
        v3.SetTimesteps(4);
        solver.SetTimesteps(4);
        Assert.Equal(solver.Timesteps, v3.Timesteps);
        if (spacing == TimestepSpacing.Linspace)
            Assert.Equal(new[] { 999, 749, 500, 250 }, v3.Timesteps);
    }
}
