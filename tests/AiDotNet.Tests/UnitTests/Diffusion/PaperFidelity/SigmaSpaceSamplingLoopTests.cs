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
        // Variance-preserving schedulers need no scaling: DDIM ends on the data point with or without it.
        var model = new TinyPoints(new DDIMScheduler<double>(Config()));

        AssertOnTarget(model.GeneratePointCloud("a", numPoints: 4, numInferenceSteps: 20, guidanceScale: 1.0, seed: 7));
    }
}
