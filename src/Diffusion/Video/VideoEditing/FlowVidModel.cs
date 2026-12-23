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

namespace AiDotNet.Diffusion.Video.VideoEditing;

/// <summary>
/// FlowVid optical flow guided video-to-video synthesis.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "FlowVid: Taming Imperfect Optical Flows for Consistent Video-to-Video Synthesis" (2024)</item></list></para>
/// <para><b>For Beginners:</b> FlowVid uses optical flow (tracking pixel movement between frames) to guide video-to-video synthesis. This ensures that edits follow the natural motion in the original video for temporal consistency.</para>
/// <para>
/// FlowVid uses optical flow to guide video-to-video synthesis, maintaining temporal consistency by
/// warping features along motion trajectories. The method handles imperfect optical flows through
/// a flow-guided attention mechanism that adaptively weighs contributions from neighboring frames.
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Optical Flow Guidance + Flow-Guided Attention
/// - Latent channels: 4
/// - Default: 24 frames at 8 FPS
/// - Supports I2V: No | T2V: Yes | V2V: Yes
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 30 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 24, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new FlowVidModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var edited = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.VideoToVideo)]
[ModelTask(ModelTask.TextToVideo)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FlowVid: Taming Imperfect Optical Flows for Consistent Video-to-Video Synthesis", "https://arxiv.org/abs/2312.17681", Year = 2023, Authors = "Liang et al.")]
public partial class FlowVidModel<T> : VideoDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_temporalVAE);
    }

    private const int LATENT_CHANNELS = 4;
    private const int CONTEXT_DIM = 768;
    private const int DEFAULT_NUM_FRAMES = 24;
    private const int DEFAULT_FPS = 8;

    private VideoUNetPredictor<T>? _predictor;
    private TemporalVAE<T>? _temporalVAE;
    private readonly IConditioningModule<T>? _conditioner;
    // Captured seed for the DEFERRED (lazy) initialization path: the constructor only eagerly builds the
    // sub-models when an explicit predictor/VAE is supplied, so without storing the seed the lazy
    // EnsureInitialized() built them with a null seed — silently dropping seed:42 and giving every
    // construction different weights (the systemic reproducibility bug). The sub-models themselves honor
    // the seed correctly; it just was not reaching this path.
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
    public override bool SupportsImageToVideo => false;
    /// <inheritdoc />
    public override bool SupportsTextToVideo => true;
    /// <inheritdoc />
    public override bool SupportsVideoToVideo => true;


    /// <summary>
    /// Initializes a new instance of FlowVidModel with full customization support.
    /// </summary>
    public FlowVidModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        VideoUNetPredictor<T>? predictor = null,
        TemporalVAE<T>? temporalVAE = null,
        IConditioningModule<T>? conditioner = null,
        int defaultNumFrames = DEFAULT_NUM_FRAMES,
        int defaultFPS = DEFAULT_FPS,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            // The base model's noise process: scaled_linear 0.00085 to 0.012, epsilon (Stable Diffusion 1.5 scheduler_config.json (FlowVid edits Stable Diffusion 1.5)).
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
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
        VideoUNetPredictor<T>? predictor,
        TemporalVAE<T>? temporalVAE,
        int? seed)
    {
        // Thread the seed through to BOTH sub-models instead of dropping it — a prerequisite for
        // reproducible construction. (NOTE: the shared diffusion weight-init path still draws from a
        // process-global RNG, so seeded construction is not yet fully deterministic library-wide; that is
        // a separate systemic fix. Passing the seed here is correct and required for that fix to take.)
        _predictor = predictor ?? new VideoUNetPredictor<T>(
            inputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            numHeads: PredictorSize.NumHeads ?? 8,
            contextDim: CONTEXT_DIM,
            seed: seed,
            numTemporalLayers: PredictorSize.NumTemporalLayers ?? 1);

        _temporalVAE = temporalVAE ?? new TemporalVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numTemporalLayers: VaeSize.NumTemporalLayers ?? 3,
            temporalKernelSize: 3,
            causalMode: false,
            latentScaleFactor: 0.18215,
            seed: seed);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictVideoNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> motionEmbedding)
    {
        EnsureInitialized();
        // The 3D U-Net convolves [batch, channels, frames, height, width]; latents here are frames-first.
        return SwapFrameAndChannelAxes(_predictor.PredictNoiseWithImageCondition(
            SwapFrameAndChannelAxes(latents), timestep, imageEmbedding, textConditioning: null));
    }

    /// <inheritdoc />
    /// <remarks>The 3D U-Net takes the image latent itself, added to every frame's features.</remarks>
    protected override bool ConditionsOnFirstLatentFrame => false;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "FlowVid",
            Version = "1.0",
            Description = "FlowVid optical flow guided video-to-video synthesis.",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "optical-flow-v2v");
        metadata.SetProperty("open_source", true);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_frames", DEFAULT_NUM_FRAMES);
        return metadata;
    }
}
