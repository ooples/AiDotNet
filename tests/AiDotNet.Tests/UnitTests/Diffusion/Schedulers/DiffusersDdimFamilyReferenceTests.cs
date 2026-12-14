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
/// DDPM, DDIM, PNDM and LCM against diffusers (issue #2894): Stable Diffusion's scaled-linear betas in float64,
/// timestep_spacing="trailing", clip_sample=False, set_alpha_to_one=False (DDIM and PNDM end on alpha_cumprod[0]), the toy model output m(x) = 0.1 x + 0.05 from
/// x = [1, -0.5, 0.25, 2], and noise z_i = sin(1.3 (step + 1) (i + 1)) patched into diffusers' randn_tensor.
/// The values come from tools/reference-data/diffusers_ddim_family_reference.py.
/// </summary>
public class DiffusersDdimFamilyReferenceTests
{
    private const double Tolerance = 1e-9;
    private const double Target = 0.5;
    private static readonly double[] InitialSample = { 1.0, -0.5, 0.25, 2.0 };

    private static SchedulerConfig<double> Config(DiffusionPredictionType predictionType = DiffusionPredictionType.Epsilon) =>
        new(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, clipSample: false, predictionType: predictionType);

    private static double[] Run(INoiseScheduler<double> scheduler, int steps, double eta, bool withNoise)
    {
        scheduler.SetTimesteps(steps);
        var sample = new Vector<double>(InitialSample);
        int step = 0;
        foreach (int t in scheduler.Timesteps)
        {
            var output = new Vector<double>(sample.Length);
            var noise = new Vector<double>(sample.Length);
            for (int i = 0; i < sample.Length; i++)
            {
                output[i] = 0.1 * sample[i] + 0.05;
                noise[i] = Math.Sin(1.3 * (step + 1) * (i + 1));
            }

            sample = scheduler.Step(output, t, sample, eta, withNoise ? noise : null);
            step++;
        }

        return sample.ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"[{i}] expected {expected[i]:R}, got {actual[i]:R}");
    }

    /// <summary>
    /// The ideal epsilon predictor for data that is a point mass at <see cref="Target"/>:
    /// eps = (x - sqrt(a_t) * 0.5) / sqrt(1 - a_t). A correct sampler returns about 0.5 from any start.
    /// </summary>
    private static double[] GenerateWithIdealPredictor(INoiseScheduler<double> scheduler, int steps)
    {
        Func<Tensor<double>, int, Tensor<double>> ideal = (x, t) =>
        {
            double alpha = scheduler.GetAlphaCumulativeProduct(t);
            var data = x.ToVector();
            var eps = new Vector<double>(data.Length);
            for (int i = 0; i < data.Length; i++)
                eps[i] = (data[i] - Math.Sqrt(alpha) * Target) / Math.Sqrt(1.0 - alpha);
            return new Tensor<double>(x.Shape.ToArray(), eps);
        };

        var model = new DDPMModel<double>(scheduler, ideal);
        return model.Generate(new[] { 1, 1, 2, 2 }, steps, 42).ToVector().ToArray();
    }

    // Bug 1: DDPM used the single-step Betas[t] / Alphas[t] for a strided transition and ended on
    // alpha_cumprod[0] with noise instead of alpha_cumprod = 1.
    [Fact(Timeout = 120000)]
    public async Task Ddpm_StridedPosterior_MatchesDiffusers()
    {
        await Task.Yield();
        var scheduler = new DDPMScheduler<double>(Config());
        AssertClose(DdpmExpected, Run(scheduler, 10, 0.0, withNoise: true));
    }

    [Fact(Timeout = 120000)]
    public async Task DdpmModel_Generate_IdealPredictor_ReturnsTarget()
    {
        await Task.Yield();
        var result = GenerateWithIdealPredictor(new DDPMScheduler<double>(Config()), 20);
        Assert.All(result, v => Assert.True(Math.Abs(v - Target) < 1e-6, $"expected {Target}, got {v:R}"));
    }

    // Bug 2: DDIM and PNDM treated every model output as epsilon.
    [Theory(Timeout = 120000)]
    [InlineData(DiffusionPredictionType.Epsilon)]
    [InlineData(DiffusionPredictionType.VPrediction)]
    [InlineData(DiffusionPredictionType.Sample)]
    public async Task Ddim_PredictionType_MatchesDiffusers(DiffusionPredictionType predictionType)
    {
        await Task.Yield();
        var scheduler = new DDIMScheduler<double>(Config(predictionType));
        AssertClose(DdimExpected(predictionType), Run(scheduler, 10, 0.0, withNoise: false));
    }

    // Bugs 2 and 3: PNDM ran a PRK warm-up the samplers could not drive and ignored the prediction type; it now
    // follows diffusers' skip_prk_steps=True (PLMS with the repeated second timestep).
    [Theory(Timeout = 120000)]
    [InlineData(DiffusionPredictionType.Epsilon)]
    [InlineData(DiffusionPredictionType.VPrediction)]
    public async Task Pndm_Plms_MatchesDiffusers(DiffusionPredictionType predictionType)
    {
        await Task.Yield();
        var scheduler = new PNDMScheduler<double>(Config(predictionType));
        AssertClose(PndmExpected(predictionType), Run(scheduler, 10, 0.0, withNoise: false));
    }

    [Fact(Timeout = 120000)]
    public async Task Pndm_Timesteps_AreDiffusersPlmsSchedule()
    {
        await Task.Yield();
        var scheduler = new PNDMScheduler<double>(Config());
        scheduler.SetTimesteps(10);
        Assert.Equal(new[] { 999, 899, 899, 799, 699, 599, 499, 399, 299, 199, 99 }, scheduler.Timesteps);
    }

    // Bug 8: LCM timesteps were offset (980, 880, ...) and eta > 0 noise was added on top of the implied noise.
    [Fact(Timeout = 120000)]
    public async Task Lcm_Timesteps_AreDiffusersOriginSchedule()
    {
        await Task.Yield();
        var scheduler = new LCMScheduler<double>(Config());
        scheduler.SetTimesteps(4);
        Assert.Equal(LcmTimesteps4, scheduler.Timesteps);
        scheduler.SetTimesteps(10);
        Assert.Equal(LcmTimesteps10, scheduler.Timesteps);
    }

    [Fact(Timeout = 120000)]
    public async Task Lcm_FreshNoise_MatchesDiffusers()
    {
        await Task.Yield();
        var scheduler = new LCMScheduler<double>(Config());
        AssertClose(LcmExpected, Run(scheduler, 4, 1.0, withNoise: true));
    }

    // Bug 9: the base grid used an integer stride, so 500 < N < 1000 stopped early (N = 600 ended at t = 400).
    [Theory(Timeout = 120000)]
    [InlineData(600)]
    [InlineData(30)]
    [InlineData(7)]
    public async Task SetTimesteps_IsDiffusersTrailingGrid(int steps)
    {
        await Task.Yield();
        var scheduler = new DDIMScheduler<double>(Config());
        scheduler.SetTimesteps(steps);
        var expected = Enumerable.Range(0, steps)
            .Select(i => (int)Math.Round(1000 - i * (1000.0 / steps), MidpointRounding.ToEven) - 1).ToArray();
        Assert.Equal(expected, scheduler.Timesteps);
        Assert.Equal(TrailingGridEnds[steps], new[] { scheduler.Timesteps[0], scheduler.Timesteps[^1] });
    }

    [Fact(Timeout = 120000)]
    public async Task DdimModel_Generate600Steps_IdealPredictor_ReturnsTarget()
    {
        await Task.Yield();
        var result = GenerateWithIdealPredictor(new DDIMScheduler<double>(Config()), 600);
        Assert.All(result, v => Assert.True(Math.Abs(v - Target) < 0.1, $"expected about {Target}, got {v:R}"));
    }

    private static readonly System.Collections.Generic.Dictionary<int, int[]> TrailingGridEnds = new()
    {
        [600] = new[] { 999, 1 },
        [30] = new[] { 999, 32 },
        [7] = new[] { 999, 142 },
    };

    private static readonly double[] DdpmExpected = { 12.26601543562481, -4.551369401287197, -0.06367353370299231, 12.34989393546452 };
    private static readonly double[] LcmExpected = { 12.835198354291718, -4.83482916882055, 0.29280384928269354, 15.643171418739005 };
    private static readonly int[] LcmTimesteps4 = { 999, 759, 499, 259 };
    private static readonly int[] LcmTimesteps10 = { 999, 899, 799, 699, 599, 499, 399, 299, 199, 99 };

    private static double[] DdimExpected(DiffusionPredictionType predictionType) => predictionType switch
    {
        DiffusionPredictionType.VPrediction => new[] { 0.6901928695568583, -0.4411567195631165, 0.12451807499687094, 1.4444259289701749 },
        DiffusionPredictionType.Sample => new[] { 0.12577727293645408, 0.01909485075718544, 0.07243606184681974, 0.19689888772263306 },
        _ => new[] { 10.336684484426046, -6.069442740493779, 2.133620871966131, 21.274102634372603 },
    };

    private static double[] PndmExpected(DiffusionPredictionType predictionType) => predictionType switch
    {
        DiffusionPredictionType.VPrediction => new[] { 0.6922394905909013, -0.4415329959338563, 0.1253532473285225, 1.4480878149407401 },
        _ => new[] { 9.866697471867255, -5.791715109408668, 2.0374911812292895, 20.305639192717855 },
    };
}
