using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// Issue #2894 items 4-7 and 10, against Hugging Face diffusers 0.43 (float64 tables, trailing timestep spacing,
/// Stable Diffusion's scaled-linear betas). The scheduler loops start from x = [1, -0.5, 0.25, 2] and call the fake
/// model m = 0.1 * scale_model_input(x) + 0.05 once per entry of the timestep list, exactly as the diffusers loop
/// <c>for t in s.timesteps: x = s.step(0.1 * s.scale_model_input(x, t) + 0.05, t, x).prev_sample</c>.
/// </summary>
public class SamplerSpaceAndTrainingTargetReferenceTests
{
    private const double Tolerance = 1e-9;
    private static readonly double[] InitialSample = { 1.0, -0.5, 0.25, 2.0 };

    private static SchedulerConfig<double> Config(DiffusionPredictionType predictionType = DiffusionPredictionType.Epsilon) =>
        new(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, predictionType: predictionType);

    private static double[] RunFakeModelLoop(INoiseScheduler<double> scheduler, int steps)
    {
        scheduler.SetTimesteps(steps);
        var scaling = scheduler as INoiseSchedulerInputScaling<double>;
        var sample = new Vector<double>(InitialSample);
        foreach (int t in scheduler.Timesteps)
        {
            var input = scaling is null
                ? sample
                : scaling.ScaleModelInput(new Tensor<double>(new[] { sample.Length }, sample), t).ToVector();
            var output = new Vector<double>(input.Select(v => (0.1 * v) + 0.05).ToArray());
            sample = scheduler.Step(output, t, sample, 0.0);
        }

        return sample.ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static INoiseScheduler<double> CreateScheduler(string name, SchedulerConfig<double> config) => name switch
    {
        "Euler" => new EulerDiscreteScheduler<double>(config),
        "EulerAncestral" => new EulerAncestralDiscreteScheduler<double>(config),
        "LMS" => new LMSDiscreteScheduler<double>(config),
        "Heun" => new HeunDiscreteScheduler<double>(config),
        "DPMSolverSDE" => new DPMSolverSDEScheduler<double>(config, seed: 1),
        "DPMSolverSinglestep" => new DPMSolverSinglestepScheduler<double>(config),
        "DEIS" => new DEISMultistepScheduler<double>(config),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    /// <summary>
    /// The exact epsilon of a point-mass data distribution at 0.5 for a variance-preserving model input.
    /// </summary>
    private static Func<Tensor<double>, int, Tensor<double>> IdealPointMassPredictor(INoiseScheduler<double> scheduler)
        => (x, t) =>
        {
            double a = scheduler.GetAlphaCumulativeProduct(t);
            var eps = x.ToVector().Select(v => (v - (Math.Sqrt(a) * 0.5)) / Math.Sqrt(1.0 - a)).ToArray();
            return new Tensor<double>(x.Shape.ToArray(), new Vector<double>(eps));
        };

    // Item 4: sigma-space schedulers scale the initial noise to sigma_max and the model input back to unit variance.
    [Theory]
    [InlineData("LMS")]
    [InlineData("Heun")]
    [InlineData("EulerAncestral")]
    [InlineData("DPMSolverSDE")]
    public void SigmaSpaceScheduler_ExposesDiffusersInputScaling(string name)
    {
        var scheduler = CreateScheduler(name, Config());
        var scaling = Assert.IsAssignableFrom<INoiseSchedulerInputScaling<double>>(scheduler);
        scheduler.SetTimesteps(10);

        // diffusers init_noise_sigma (trailing spacing) = sigma_max = sqrt((1 - a_999) / a_999).
        double a999 = scheduler.GetAlphaCumulativeProduct(999);
        double sigmaMax = Math.Sqrt((1.0 - a999) / a999);
        Assert.Equal(14.614636, scaling.InitialNoiseSigma, 5);
        Assert.Equal(sigmaMax, scaling.InitialNoiseSigma, 12);

        // scale_model_input = x / sqrt(sigma^2 + 1) = sqrt(a_t) x.
        double a899 = scheduler.GetAlphaCumulativeProduct(899);
        var scaled = scaling.ScaleModelInput(new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { 3.0, -1.0 })), 899);
        var scaledValues = scaled.ToVector();
        Assert.Equal(3.0 * Math.Sqrt(a899), scaledValues[0], 12);
        Assert.Equal(-Math.Sqrt(a899), scaledValues[1], 12);
    }

    // Items 4, 5 and 7: every scheduler recovers the point mass through the public Generate loop (it returned
    // [7.5, -2.9, 20.1, -0.5] with LMS, 0.4898 with Euler and DPM singlestep, and threw with Heun).
    [Theory]
    [InlineData("Euler")]
    [InlineData("EulerAncestral")]
    [InlineData("LMS")]
    [InlineData("Heun")]
    [InlineData("DPMSolverSDE")]
    [InlineData("DPMSolverSinglestep")]
    public void Generate_IdealPointMassPredictor_ReturnsTheDataPoint(string name)
    {
        var scheduler = CreateScheduler(name, Config());
        var model = new DDPMModel<double>(scheduler, IdealPointMassPredictor(scheduler));

        var result = model.Generate(new[] { 1, 1, 2, 2 }, 20, 42).ToVector().ToArray();

        AssertClose(new[] { 0.5, 0.5, 0.5, 0.5 }, result, 1e-6);
    }

    [Theory]
    [InlineData("LMS")]
    [InlineData("Heun")]
    public async Task GenerateAsync_IdealPointMassPredictor_ReturnsTheDataPoint(string name)
    {
        var scheduler = CreateScheduler(name, Config());
        var model = new DDPMModel<double>(scheduler, IdealPointMassPredictor(scheduler));

        var result = (await model.GenerateAsync(new[] { 1, 1, 2, 2 }, 20, 42)).ToVector().ToArray();

        AssertClose(new[] { 0.5, 0.5, 0.5, 0.5 }, result, 1e-6);
    }

    // Item 5: diffusers repeats every timestep after the first, so the corrector is conditioned on the next timestep.
    [Fact]
    public void Heun_TimestepsRepeatAsInDiffusers()
    {
        var scheduler = new HeunDiscreteScheduler<double>(Config());
        scheduler.SetTimesteps(10);

        Assert.Equal(new[] { 999, 899, 899, 799, 799, 699, 699, 599, 599, 499, 499, 399, 399, 299, 299, 199, 199, 99, 99 },
            scheduler.Timesteps);
    }

    [Theory]
    [InlineData(DiffusionPredictionType.Epsilon, new[] { 0.13808585895178488, -0.9251295983151245, -0.3935218696816698, 0.8468961637963913 })]
    [InlineData(DiffusionPredictionType.VPrediction, new[] { -0.010556631693947775, -0.0954867729358156, -0.05302170231488168, 0.046063462467297464 })]
    [InlineData(DiffusionPredictionType.Sample, new[] { 0.05757871175907919, 0.05366282101241962, 0.05562076638574941, 0.06018930559018557 })]
    public void Heun_FakeModelLoop_MatchesDiffusers(DiffusionPredictionType predictionType, double[] expected)
    {
        var result = RunFakeModelLoop(new HeunDiscreteScheduler<double>(Config(predictionType)), 10);
        AssertClose(expected, result, Tolerance);
    }

    // Item 6: DEIS is the variance-preserving log-rho multistep solver of diffusers' DEISMultistepScheduler.
    [Fact]
    public void Deis_FirstStep_MatchesDiffusers()
    {
        var scheduler = new DEISMultistepScheduler<double>(Config(), order: 2);
        scheduler.SetTimesteps(10);

        var result = scheduler.Step(new Vector<double>(new[] { 0.15 }), scheduler.Timesteps[0], new Vector<double>(new[] { 1.0 }), 0.0);

        Assert.Equal(1.638449607599922, result[0], 10);
    }

    [Theory]
    [InlineData(1, DiffusionPredictionType.Epsilon, new[] { 10.33668448442604, -6.0694427404937805, 2.133620871966131, 21.274102634372596 })]
    [InlineData(1, DiffusionPredictionType.VPrediction, new[] { 0.6901928695568583, -0.4411567195631165, 0.12451807499687093, 1.4444259289701746 })]
    [InlineData(1, DiffusionPredictionType.Sample, new[] { 0.12577727293645397, 0.019094850757185478, 0.07243606184681971, 0.19689888772263298 })]
    [InlineData(2, DiffusionPredictionType.Epsilon, new[] { 10.079942980883489, -5.91771812979619, 2.081112425543649, 20.74505038800327 })]
    [InlineData(2, DiffusionPredictionType.VPrediction, new[] { 0.7456644687303766, -0.47113533384000833, 0.13726456744518412, 1.5568643371106332 })]
    [InlineData(2, DiffusionPredictionType.Sample, new[] { 0.12497848092309038, 0.01956963795019548, 0.07227405943664292, 0.19525104290502038 })]
    [InlineData(3, DiffusionPredictionType.Epsilon, new[] { 10.052823388012506, -5.901602327807926, 2.075610530102287, 20.68910719855945 })]
    [InlineData(3, DiffusionPredictionType.VPrediction, new[] { 0.7551485555654761, -0.47634070904294007, 0.139403923261268, 1.5761413986377528 })]
    [InlineData(3, DiffusionPredictionType.Sample, new[] { 0.12488662918346521, 0.01962433112854836, 0.07225548015600679, 0.1950614945534097 })]
    public void Deis_TenSteps_MatchesDiffusers(int order, DiffusionPredictionType predictionType, double[] expected)
    {
        var result = RunFakeModelLoop(new DEISMultistepScheduler<double>(Config(predictionType), order), 10);
        AssertClose(expected, result, Tolerance);
    }

    [Fact]
    public void Deis_ThirdOrderTwentySteps_MatchesDiffusers()
    {
        // 20 steps (>= 15) runs the full third order up to the last step.
        var result = RunFakeModelLoop(new DEISMultistepScheduler<double>(Config(), order: 3), 20);
        AssertClose(new[] { 9.95426946901532, -5.84319461002286, 2.0555374294962254, 20.485912188374108 }, result, Tolerance);
    }

    // Item 7: DPM-Solver++(2S) in variance-preserving space with stored model outputs (it reduced to Euler).
    [Theory]
    [InlineData(10, DiffusionPredictionType.Epsilon, new[] { 10.093845383664831, -5.92854783681047, 2.0826487734271795, 20.775440863981697 })]
    [InlineData(10, DiffusionPredictionType.VPrediction, new[] { 0.7164562752078578, -0.45659324507294197, 0.129931515067458, 1.4984892887283912 })]
    [InlineData(10, DiffusionPredictionType.Sample, new[] { 0.09391645930197014, 0.03545231831312841, 0.06468438880754927, 0.1328925532945313 })]
    [InlineData(5, DiffusionPredictionType.Epsilon, new[] { 10.474088764899678, -6.153376587072767, 2.1603560889134528, 21.55906566621464 })]
    // 11 steps: the trailing grid is non-uniform (999, 908, 817, ...), so this also checks the base timestep grid (#2894 item 9).
    [InlineData(11, DiffusionPredictionType.Epsilon, new[] { 10.057359599830338, -5.906881627858597, 2.07523898598587, 20.70018708495629 })]
    [InlineData(11, DiffusionPredictionType.VPrediction, new[] { 0.7343956177612406, -0.4668770899096064, 0.13375926392581708, 1.5352440895418045 })]
    [InlineData(11, DiffusionPredictionType.Sample, new[] { 0.09179855605652441, 0.03659768658741551, 0.06419812132196996, 0.128599135702597 })]
    public void DpmSolverSinglestep_MatchesDiffusers(int steps, DiffusionPredictionType predictionType, double[] expected)
    {
        var result = RunFakeModelLoop(new DPMSolverSinglestepScheduler<double>(Config(predictionType)), steps);
        AssertClose(expected, result, Tolerance);
    }

    // Item 10: the denoising loss regresses onto the target of the scheduler's prediction type.
    public enum TargetCase
    {
        Epsilon,
        VarPreservingV,
        Sample,
        FlowVelocity,
    }

    [Theory]
    [InlineData(TargetCase.Epsilon)]
    [InlineData(TargetCase.VarPreservingV)]
    [InlineData(TargetCase.Sample)]
    [InlineData(TargetCase.FlowVelocity)]
    public void ComputeLoss_TargetFollowsPredictionType(TargetCase targetCase)
    {
        INoiseScheduler<double> scheduler = targetCase switch
        {
            TargetCase.Epsilon => new DDPMScheduler<double>(Config()),
            TargetCase.VarPreservingV => new DDPMScheduler<double>(Config(DiffusionPredictionType.VPrediction)),
            TargetCase.Sample => new DDPMScheduler<double>(Config(DiffusionPredictionType.Sample)),
            _ => new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow()),
        };
        Assert.Equal(targetCase == TargetCase.FlowVelocity ? DiffusionPredictionType.VPrediction
            : targetCase == TargetCase.VarPreservingV ? DiffusionPredictionType.VPrediction
            : targetCase == TargetCase.Sample ? DiffusionPredictionType.Sample
            : DiffusionPredictionType.Epsilon, scheduler.Config.PredictionType);

        var clean = new[] { 0.5, -0.25, 1.0, 0.75 };
        var noise = new[] { 0.3, 1.2, -0.7, -1.1 };
        const int timestep = 600;
        double a = scheduler.GetAlphaCumulativeProduct(timestep);
        var expectedTarget = Enumerable.Range(0, clean.Length).Select(i => targetCase switch
        {
            TargetCase.Epsilon => noise[i],
            TargetCase.VarPreservingV => (Math.Sqrt(a) * noise[i]) - (Math.Sqrt(1.0 - a) * clean[i]),
            TargetCase.Sample => clean[i],
            _ => noise[i] - clean[i],
        }).ToArray();

        // A predictor that outputs exactly the expected target has zero loss; one that outputs the noise does not
        // (except for epsilon prediction, where they coincide).
        var exact = new DDPMModel<double>(scheduler,
            (x, t) => new Tensor<double>(x.Shape.ToArray(), new Vector<double>(expectedTarget)));
        var shape = new[] { 1, 1, 2, 2 };
        double loss = exact.ComputeLoss(new Tensor<double>(shape, new Vector<double>(clean)),
            new Tensor<double>(shape, new Vector<double>(noise)), new[] { timestep });
        Assert.Equal(0.0, loss, 12);

        double expectedNoiseLoss = Enumerable.Range(0, clean.Length)
            .Average(i => (noise[i] - expectedTarget[i]) * (noise[i] - expectedTarget[i]));
        var noisePredictor = new DDPMModel<double>(scheduler,
            (x, t) => new Tensor<double>(x.Shape.ToArray(), new Vector<double>(noise)));
        double noiseLoss = noisePredictor.ComputeLoss(new Tensor<double>(shape, new Vector<double>(clean)),
            new Tensor<double>(shape, new Vector<double>(noise)), new[] { timestep });
        Assert.Equal(expectedNoiseLoss, noiseLoss, 12);
    }
}
