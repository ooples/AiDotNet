using System;
using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// Issue #3087: every generation loop scales a sigma-space scheduler's sample as diffusers does
/// (<c>latents * init_noise_sigma</c>, <c>scale_model_input</c> before each denoiser call and the sigma-space
/// <c>add_noise</c> start). The denoiser is the exact epsilon of the point mass x0 = 0.5 for a variance-preserving input,
/// so with <see cref="EulerDiscreteScheduler{T}"/> (whose last sigma is 0) a loop that feeds the denoiser its documented
/// input ends exactly on 0.5. diffusers' Euler loop with the scaling ends at 0.5 (3e-8 with float32 sigmas); without it
/// at 0.489846, which is what the audio, video and 3D loops returned.
/// </summary>
public class SigmaSpaceSamplingLoopTests
{
    private const double Target = 0.5;

    private static SchedulerConfig<double> Config() =>
        new(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, false, DiffusionPredictionType.Epsilon);

    private static void AssertOnTarget(Tensor<double> result)
    {
        var values = result.ToArray();
        Assert.NotEmpty(values);
        double maxError = values.Max(v => Math.Abs(v - Target));
        Assert.True(maxError < 1e-9, $"max |x - 0.5| = {maxError:R}");
    }

    private sealed class IdealDenoiser : NoisePredictorBase<double>
    {
        private readonly INoiseScheduler<double> _scheduler;

        public IdealDenoiser(INoiseScheduler<double> scheduler) => _scheduler = scheduler;

        public override int InputChannels => 1;
        public override int OutputChannels => 1;
        public override int BaseChannels => 1;
        public override int TimeEmbeddingDim => 1;
        public override bool SupportsCFG => false;
        public override bool SupportsCrossAttention => false;
        public override int ContextDimension => 0;

        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
        {
            double a = _scheduler.GetAlphaCumulativeProduct(timestep);
            var eps = noisySample.ToArray().Select(v => (v - (Math.Sqrt(a) * Target)) / Math.Sqrt(1.0 - a)).ToArray();
            return new Tensor<double>(noisySample.Shape.ToArray(), new Vector<double>(eps));
        }
    }

    private sealed class IdentityVae : VAEModelBase<double>
    {
        public override int InputChannels => 1;
        public override int LatentChannels => 1;
        public override int DownsampleFactor => 1;
        public override double LatentScaleFactor => 1.0;
        public override Tensor<double> Encode(Tensor<double> image, bool sampleMode = true) => image;
        public override (Tensor<double> Mean, Tensor<double> LogVariance) EncodeWithDistribution(Tensor<double> image)
            => (image, new Tensor<double>(image.Shape.ToArray()));
        public override Tensor<double> Decode(Tensor<double> latent) => latent;
        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class FixedConditioner : IConditioningModule<double>
    {
        public int EmbeddingDimension => 1;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;
        public Tensor<double> Encode(Tensor<double> input) => new(new[] { 1, 1, 1 });
        public Tensor<double> EncodeText(Tensor<double> tokenIds, Tensor<double>? attentionMask = null) => new(new[] { 1, 1, 1 });
        public Tensor<double> GetPooledEmbedding(Tensor<double> sequenceEmbeddings) => new(new[] { 1, 1 });
        public Tensor<double> GetUnconditionalEmbedding(int batchSize) => new(new[] { batchSize, 1, 1 });
        public Tensor<double> Tokenize(string text) => new(new[] { 1, 1 });
        public Tensor<double> TokenizeBatch(string[] texts) => new(new[] { texts.Length, 1 });
    }

    private sealed class TinyAudio : AudioDiffusionModelBase<double>
    {
        private readonly IdealDenoiser _denoiser;
        private readonly IdentityVae _vae = new();
        private readonly FixedConditioner _conditioner = new();

        public TinyAudio(INoiseScheduler<double> scheduler)
            : base(scheduler: scheduler, sampleRate: 1600, defaultDurationSeconds: 0.1, melChannels: 8)
        {
            _denoiser = new IdealDenoiser(scheduler);
            HopLength = 160;
        }

        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => _denoiser;
        public override IConditioningModule<double>? Conditioner => _conditioner;
        public override int LatentChannels => 1;
        public override bool SupportsTextToAudio => true;
        public override bool SupportsTextToMusic => false;
        public override bool SupportsTextToSpeech => true;
        public override bool SupportsAudioToAudio => true;

        // The loops are under test, not the mel front end: the "waveform" is the mel spectrogram itself.
        public override Tensor<double> WaveformToMelSpectrogram(Tensor<double> waveform) => waveform;
        public override Tensor<double> MelSpectrogramToWaveform(Tensor<double> melSpectrogram) => melSpectrogram;
    }

    private sealed class TinyVideo : VideoDiffusionModelBase<double>
    {
        private readonly IdealDenoiser _denoiser;
        private readonly IdentityVae _vae = new();
        private readonly FixedConditioner _conditioner = new();

        public TinyVideo(INoiseScheduler<double> scheduler)
            : base(scheduler: scheduler, defaultNumFrames: 2, defaultFPS: 2)
            => _denoiser = new IdealDenoiser(scheduler);

        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => _denoiser;
        public override IConditioningModule<double>? Conditioner => _conditioner;
        public override int LatentChannels => 1;
        public override bool SupportsImageToVideo => false;
        public override bool SupportsTextToVideo => true;
        public override bool SupportsVideoToVideo => true;

        protected override Tensor<double> EncodeVideoToLatent(Tensor<double> video) => video;
        protected override Tensor<double> DecodeVideoLatents(Tensor<double> latents) => latents;

        /// <summary>One scheduler step, inside a generation's ancestral-noise scope when <paramref name="rng"/> is set.</summary>
        public Tensor<double> Step(Tensor<double> latents, Tensor<double> prediction, int timestep, Random? rng)
        {
            if (rng is null)
                return SchedulerStepVideo(latents, prediction, timestep);
            using var scope = UseAncestralStepNoise(rng);
            return SchedulerStepVideo(latents, prediction, timestep);
        }
    }

    private sealed class TinyPoints : ThreeDDiffusionModelBase<double>
    {
        private readonly IdealDenoiser _denoiser;
        private readonly IdentityVae _vae = new();
        private readonly FixedConditioner _conditioner = new();

        public TinyPoints(INoiseScheduler<double> scheduler)
            : base(scheduler: scheduler, defaultPointCount: 4)
            => _denoiser = new IdealDenoiser(scheduler);

        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => _denoiser;
        public override IConditioningModule<double>? Conditioner => _conditioner;
        public override int LatentChannels => 1;
        public override bool SupportsPointCloud => true;
        public override bool SupportsMesh => false;
        public override bool SupportsTexture => false;
        public override bool SupportsNovelView => false;
        public override bool SupportsScoreDistillation => false;

        protected override Tensor<double> NormalizePointCloud(Tensor<double> pointCloud) => pointCloud;
    }

    private static Tensor<double> Constant(int[] shape, double value)
        => new(shape, new Vector<double>(Enumerable.Repeat(value, shape.Aggregate(1, (a, b) => a * b)).ToArray()));

    [Fact]
    public void LatentGenerateFromText_Control_EndsOnTheDataPoint()
    {
        var model = new TinyAudio(new EulerDiscreteScheduler<double>(Config()));

        AssertOnTarget(model.GenerateFromText("a", null, width: 8, height: 8, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }

    [Fact]
    public void AudioGenerateFromText_ScalesTheSigmaSpaceSample()
    {
        var model = new TinyAudio(new EulerDiscreteScheduler<double>(Config()));

        AssertOnTarget(model.GenerateFromText("a", numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }

    [Fact]
    public void AudioTextToSpeech_ScalesTheSigmaSpaceSample()
    {
        var model = new TinyAudio(new EulerDiscreteScheduler<double>(Config()));

        AssertOnTarget(model.TextToSpeech("a", numInferenceSteps: 20, seed: 7));
    }

    [Fact]
    public void AudioToAudio_StartsFromTheSigmaSpaceForwardProcess()
    {
        var model = new TinyAudio(new EulerDiscreteScheduler<double>(Config()));
        var input = Constant(new[] { 1, 1, 2, 8 }, -0.3);

        AssertOnTarget(model.AudioToAudio(input, "a", strength: 0.6, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }

    [Fact]
    public void AudioToAudio_ZeroStrength_KeepsTheInputUnchanged()
    {
        // Zero strength leaves no denoising steps; noising the latent with nothing to remove it returned noise.
        var model = new TinyAudio(new EulerDiscreteScheduler<double>(Config()));
        var input = Constant(new[] { 1, 1, 2, 8 }, -0.3);

        var result = model.AudioToAudio(input, "a", strength: 0.0, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7);

        Assert.Equal(input.ToArray(), result.ToArray());
    }

    [Fact]
    public void VideoStep_AncestralScheduler_DrawsStepNoiseFromTheGenerationsGenerator()
    {
        // diffusers' EulerAncestralDiscreteScheduler always takes its ancestral step, with noise from the pipeline's
        // generator; eta = 0 without noise reduced it to plain Euler.
        var shape = new[] { 1, 2, 1, 2, 2 };
        var latents = Constant(shape, 1.0);
        var prediction = Constant(shape, 0.2);

        var ancestralModel = new TinyVideo(new EulerAncestralDiscreteScheduler<double>(Config()));
        ancestralModel.Scheduler.SetTimesteps(10);
        int timestep = ancestralModel.Scheduler.Timesteps[0];
        var ancestral = ancestralModel.Step(latents, prediction, timestep,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3));

        var reference = new EulerAncestralDiscreteScheduler<double>(Config());
        reference.SetTimesteps(10);
        var stepNoise = AiDotNet.Helpers.DiffusionNoiseHelper<double>.SampleGaussian(
            shape, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3));
        var expected = reference.Step(prediction.ToVector(), timestep, latents.ToVector(), 1.0, stepNoise.ToVector());
        Assert.Equal(expected.ToArray(), ancestral.ToArray());

        // Outside a generation's scope the step stays deterministic (eta = 0), and it differs from the ancestral one.
        var deterministicModel = new TinyVideo(new EulerAncestralDiscreteScheduler<double>(Config()));
        deterministicModel.Scheduler.SetTimesteps(10);
        var deterministic = deterministicModel.Step(latents, prediction, timestep, rng: null);
        var euler = new EulerAncestralDiscreteScheduler<double>(Config());
        euler.SetTimesteps(10);
        Assert.Equal(euler.Step(prediction.ToVector(), timestep, latents.ToVector(), 0.0).ToArray(), deterministic.ToArray());
        Assert.NotEqual(deterministic.ToArray(), ancestral.ToArray());
    }

    [Fact]
    public void VideoStep_DeterministicScheduler_IgnoresTheGenerator()
    {
        var shape = new[] { 1, 2, 1, 2, 2 };
        var latents = Constant(shape, 1.0);
        var prediction = Constant(shape, 0.2);
        var withRng = new TinyVideo(new EulerDiscreteScheduler<double>(Config()));
        var withoutRng = new TinyVideo(new EulerDiscreteScheduler<double>(Config()));
        withRng.Scheduler.SetTimesteps(10);
        withoutRng.Scheduler.SetTimesteps(10);
        int timestep = withRng.Scheduler.Timesteps[0];

        Assert.Equal(
            withoutRng.Step(latents, prediction, timestep, rng: null).ToArray(),
            withRng.Step(latents, prediction, timestep, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3)).ToArray());
    }

    [Fact]
    public void VideoGenerateFromText_ScalesTheSigmaSpaceSample()
    {
        var model = new TinyVideo(new EulerDiscreteScheduler<double>(Config()));

        AssertOnTarget(model.GenerateFromText("a", width: 4, height: 4, numFrames: 2, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }

    [Fact]
    public void VideoToVideo_StartsFromTheSigmaSpaceForwardProcess()
    {
        var model = new TinyVideo(new EulerDiscreteScheduler<double>(Config()));
        var input = Constant(new[] { 1, 2, 1, 4, 4 }, -0.3);

        AssertOnTarget(model.VideoToVideo(input, "a", strength: 0.6, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }

    [Fact]
    public void PointCloud_ScalesTheSigmaSpaceSample()
    {
        var model = new TinyPoints(new EulerDiscreteScheduler<double>(Config()));

        AssertOnTarget(model.GeneratePointCloud("a", numPoints: 4, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }

    [Fact]
    public void PointCloud_WithDdim_IsUnchanged()
    {
        // Variance-preserving schedulers need no scaling: DDIM ends on the data point with or without it, when its
        // last step lands on alpha_cumprod = 1 (set_alpha_to_one; with alpha_cumprod[0] it stops short of x0).
        var model = new TinyPoints(new DDIMScheduler<double>(
            new SchedulerConfig<double>(1000, 0.00085, 0.012, BetaSchedule.ScaledLinear, false, DiffusionPredictionType.Epsilon)
            { SetAlphaToOne = true }));

        AssertOnTarget(model.GeneratePointCloud("a", numPoints: 4, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }
}
