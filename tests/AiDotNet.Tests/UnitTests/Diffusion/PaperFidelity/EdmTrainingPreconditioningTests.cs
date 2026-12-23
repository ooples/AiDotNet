using System;
using System.Linq;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// Training an EDM-preconditioned model (Karras et al. 2022, Table 1) feeds the denoiser c_in (x_0 + sigma n) at
/// c_noise = ln(sigma) / 4 and regresses F with c_skip (x_0 + sigma n) + c_out F = x_0, the output contract
/// EDMDPMSolverMultistepScheduler samples with; the variance-preserving epsilon pair contradicted it.
/// </summary>
public class EdmTrainingPreconditioningTests
{
    private const double SigmaData = 0.5;

    private sealed class Probe : PlaygroundV25Model<double>
    {
        public Probe(INoiseScheduler<double>? scheduler = null) : base(scheduler: scheduler) { }

        public (Tensor<double> Input, Vector<double> Target)? Pair(double[] clean, double[] noise, int timestep) =>
            PrepareEdmTrainingPair(new Vector<double>(clean), new Vector<double>(noise), new[] { 1, clean.Length },
                new[] { timestep });

        public double ModelTimestep(int timestep) => TrainingModelTimestep(timestep);

        public double Target(int timestep) => ComputeTrainingTarget(
            new Vector<double>(new[] { 1.0 }), new Vector<double>(new[] { 0.0 }), timestep)[0];
    }

    [Fact]
    public void SigmaMax_TargetReconstructsTheCleanSample()
    {
        using var model = new Probe();
        model.Scheduler.SetTimesteps(10);
        int timestep = model.Scheduler.Timesteps[0]; // sigma_max = 80

        var pair = model.Pair(new[] { 0.0 }, new[] { 1.0 }, timestep);

        Assert.True(pair.HasValue);
        double total = (80.0 * 80.0) + (SigmaData * SigmaData);
        Assert.Equal(80.0 / Math.Sqrt(total), pair!.Value.Input.ToArray()[0], 9);
        // The epsilon target would be +1; EDM needs F = -c_skip x / c_out = -sigma_data / sqrt(total) to give D = 0.
        Assert.Equal(-SigmaData / Math.Sqrt(total), pair.Value.Target[0], 9);
        Assert.Equal(0.25 * Math.Log(80.0), model.ModelTimestep(timestep), 9);
    }

    [Fact]
    public void EveryNoiseLevel_PairMatchesTheSamplingPreconditioning()
    {
        using var model = new Probe();
        model.Scheduler.SetTimesteps(10);
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(11);
        var clean = Enumerable.Range(0, 6).Select(_ => random.NextDouble() - 0.5).ToArray();
        var noise = Enumerable.Range(0, 6).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();

        foreach (int timestep in model.Scheduler.Timesteps)
        {
            double alpha = model.Scheduler.GetAlphaCumulativeProduct(timestep);
            double sigma = Math.Sqrt((1.0 / alpha) - 1.0);
            double total = (sigma * sigma) + (SigmaData * SigmaData);
            double cIn = 1.0 / Math.Sqrt(total);
            double cSkip = SigmaData * SigmaData / total;
            double cOut = sigma * SigmaData / Math.Sqrt(total);

            var pair = model.Pair(clean, noise, timestep)!.Value;
            var input = pair.Input.ToArray();
            for (int i = 0; i < clean.Length; i++)
            {
                double sigmaSample = clean[i] + (sigma * noise[i]);
                Assert.Equal(cIn * sigmaSample, input[i], 9);
                Assert.Equal(clean[i], (cSkip * sigmaSample) + (cOut * pair.Target[i]), 9);
            }
        }
    }

    /// <summary>
    /// The shared training check compares the averaged error before and after training with a ceiling of three times the
    /// error before, which starts near that of a zero output. Against the added noise n, the error of a denoiser that has
    /// learned its target exactly is above that ceiling, because the target holds -n and x_0; against the target it is
    /// zero, and a denoiser trained towards the opposite sign is four times the start.
    /// </summary>
    [Fact]
    public void ErrorAgainstTheAddedNoise_RejectsAPerfectDenoiser_AndTheDenoisingLossRejectsANegatedOne()
    {
        const double ceiling = 3.0;
        const int length = 4096;
        using var model = new Probe();
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var clean = Enumerable.Range(0, length).Select(_ => random.NextDouble()).ToArray();
        double noiseUntrained = 0, noisePerfect = 0, lossUntrained = 0, lossNegated = 0;
        int trainTimesteps = model.Scheduler.TrainTimesteps;
        foreach (int timestep in new[] { trainTimesteps / 6, trainTimesteps / 3, trainTimesteps / 2, 2 * trainTimesteps / 3, 5 * trainTimesteps / 6 })
        {
            var noise = Enumerable.Range(0, length).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();
            var pair = model.Pair(clean, noise, timestep) ?? throw new InvalidOperationException("The scheduler is EDM-preconditioned.");
            double[] target = pair.Target.ToArray();
            noiseUntrained += noise.Sum(n => n * n);
            noisePerfect += target.Zip(noise, (f, n) => (f - n) * (f - n)).Sum();
            lossUntrained += target.Sum(f => f * f);
            lossNegated += target.Sum(f => (-f - f) * (-f - f));
        }

        Assert.True(noisePerfect > ceiling * noiseUntrained, $"{noisePerfect / noiseUntrained:F2} times the start");
        Assert.True(lossNegated > ceiling * lossUntrained, $"{lossNegated / lossUntrained:F2} times the start");
    }

    [Theory]
    [InlineData(DiffusionPredictionType.Epsilon, true)]
    [InlineData(DiffusionPredictionType.Sample, true)]
    [InlineData(DiffusionPredictionType.VPrediction, true)]
    [InlineData(DiffusionPredictionType.VPrediction, false)]
    public void EulerTraining_UsesTheTrainingTableAndNativeTarget(DiffusionPredictionType type, bool karras)
    {
        var config = new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear,
            clipSample: false, predictionType: type);
        var scheduler = new EulerDiscreteScheduler<double>(config, karras, 0.002, 700.0, continuousTimesteps: true);
        using var model = new Probe(scheduler);
        double alpha = scheduler.GetAlphaCumulativeProduct(0);
        double expected = type == DiffusionPredictionType.VPrediction ? -Math.Sqrt(1.0 - alpha)
            : type == DiffusionPredictionType.Sample ? 1.0 : 0.0;
        Assert.Null(model.Pair(new[] { 1.0 }, new[] { 0.0 }, 0));
        Assert.Equal(expected, model.Target(0), 12);
        double time = model.ModelTimestep(0);
        scheduler.SetTimesteps(25);
        Assert.Equal(time, model.ModelTimestep(0), 12);
        Assert.Equal(expected, model.Target(0), 12);
    }

    [Fact]
    public void InvertedFlow_TrainingTimeIsIndependentOfInference()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow()) { InvertSigmas = true };
        using var model = new Probe(scheduler);
        Assert.Equal(1.0, model.ModelTimestep(0));
        scheduler.SetTimesteps(1000);
        Assert.Equal(1.0, model.ModelTimestep(0));
        Assert.Equal(0.999, ((IContinuousModelTimesteps)scheduler).ModelTimestep(0), 10);
    }

    [Fact]
    public void VariancePreservingScheduler_KeepsTheEpsilonPair()
    {
        using var model = new Probe(new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        Assert.Null(model.Pair(new[] { 0.0 }, new[] { 1.0 }, 500));
        Assert.Equal(500.0, model.ModelTimestep(500));
    }
}
