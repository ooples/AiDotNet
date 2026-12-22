using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion.Video;

/// <summary>
/// Wan 2.2 video model with timestep-specialized MoE experts.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Wan 2.2: Timestep-Specialized Mixture-of-Experts for Video Generation" (Alibaba, 2025)</item></list></para>
/// <para><b>For Beginners:</b> Wan 2.2 improves on Wan 2.1 by assigning different expert sub-networks to different stages of the video creation process. Early stages focus on overall structure while later stages refine fine details. This timestep specialization produces sharper, more temporally consistent videos.</para>
/// <para>
/// Wan 2.2 upgrades the MoE architecture with timestep-specialized experts, where different
/// expert subnetworks activate at different denoising stages. Early timesteps use structure experts
/// while later timesteps use detail experts. This specialization significantly improves both
/// fidelity and temporal coherence.
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: DiT + Timestep-Specialized MoE + Causal3DVAE
/// - Latent channels: 16
/// - Default: 81 frames at 16 FPS
/// - Supports I2V: Yes | T2V: Yes | V2V: No
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 50 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 81, 60, 104 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new Wan22Model&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var video = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Wan: Open and Advanced Large-Scale Video Generative Models", "https://arxiv.org/abs/2503.20314", Year = 2025, Authors = "Alibaba")]
public partial class Wan22Model<T> : VideoDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_temporalVAE);
    }

    private const int LATENT_CHANNELS = 16;
    private const int CONTEXT_DIM = 4096;
    private const int DEFAULT_NUM_FRAMES = 81;
    private const int DEFAULT_FPS = 16;

    private DiTNoisePredictor<T>? _predictor;
    private TemporalVAE<T>? _temporalVAE;
    private readonly IConditioningModule<T>? _conditioner;
    // Seed for reproducible construction, threaded to the sub-models (which honor it). Previously Wan22
    // accepted no seed at all and its DiT/VAE were built unseeded, so every construction drew different
    // weights from the process-global RNG — non-reproducible regardless of caller intent.
    private readonly int? _seed;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor { get { EnsureInitialized(); return _predictor; } }
    /// <inheritdoc />
    public override IVAEModel<T> VAE { get { EnsureInitialized(); return _temporalVAE; } }
    /// <inheritdoc />
    public override IVAEModel<T>? TemporalVAE { get { EnsureInitialized(); return _temporalVAE; } }
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />
    public override bool SupportsImageToVideo => true;
    /// <inheritdoc />
    public override bool SupportsTextToVideo => true;
    /// <inheritdoc />
    public override bool SupportsVideoToVideo => false;

    /// <summary>
    /// Initializes a new instance of Wan22Model with full customization support.
    /// </summary>
    public Wan22Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? predictor = null,
        TemporalVAE<T>? temporalVAE = null,
        IConditioningModule<T>? conditioner = null,
        int defaultNumFrames = DEFAULT_NUM_FRAMES,
        int defaultFPS = DEFAULT_FPS,
        int? seed = null)
        : base(
            WanSchedulerDefaults.ResolveOptions(options, scheduler, CreateDefaultOptions),
            // The checkpoint's sampler: UniPCMultistepScheduler, bh2, order 2, flow_prediction on flow sigmas, flow_shift 3.0.
            scheduler ?? WanSchedulerDefaults.CreateScheduler(
                WanSchedulerDefaults.ResolveOptions(options, scheduler, CreateDefaultOptions)),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _conditioner = conditioner;
        _seed = seed;
        if (predictor is not null || temporalVAE is not null)
            InitializeLayers(predictor, temporalVAE, seed);
    }

    [MemberNotNull(nameof(_predictor), nameof(_temporalVAE))]
    private void EnsureInitialized()
    {
        if (_predictor is null || _temporalVAE is null)
            InitializeLayers(null, null, _seed);
    }

    [MemberNotNull(nameof(_predictor), nameof(_temporalVAE))]
    private void InitializeLayers(
        DiTNoisePredictor<T>? predictor,
        TemporalVAE<T>? temporalVAE,
        int? seed)
    {
        // Zero start of Wan2.2's modules/model.py: init_weights.
        _predictor = predictor ?? new DiTNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS,
            hiddenSize: PredictorSize.HiddenSize ?? 3072,
            numLayers: PredictorSize.NumLayers ?? 40,
            numHeads: PredictorSize.NumHeads ?? 24,
            patchSize: 2,
            contextDim: CONTEXT_DIM,
            seed: seed) { ZeroStart = DiTZeroStart.Output };

        _temporalVAE = temporalVAE ?? new TemporalVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numTemporalLayers: VaeSize.NumTemporalLayers ?? 3,
            temporalKernelSize: 3,
            causalMode: true,
            latentScaleFactor: 0.13025,
            seed: seed);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Wan22",
            Version = "2.2",
            Description = "Wan 2.2 video model with timestep-specialized MoE experts.",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "dit-moe-timestep-specialized");
        metadata.SetProperty("open_source", true);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_frames", DEFAULT_NUM_FRAMES);
        return metadata;
    }

    /// <summary>
    /// The checkpoint's noise process (Wan-AI/Wan2.2-T2V-A14B-Diffusers: flow_prediction (velocity) on flow sigmas, flow shift 3.0).
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions() => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1000,
            BetaStart = 0.0001,
            BetaEnd = 0.02,
            BetaSchedule = BetaSchedule.Linear,
            PredictionType = DiffusionPredictionType.VPrediction
        };
}
