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
/// FateZero zero-shot video editing via attention blending.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "FateZero: Fusing Attentions for Zero-shot Text-based Video Editing" (Qi et al., 2023)</item></list></para>
/// <para><b>For Beginners:</b> FateZero performs zero-shot video editing by blending attention patterns from the original and edited videos. It requires no training or fine-tuning - just describe the desired change and it applies it consistently across frames.</para>
/// <para>
/// FateZero enables zero-shot video editing by fusing self-attention maps from the source video's
/// DDIM inversion with cross-attention maps from the target prompt. This attention blending preserves
/// the original video's motion and structure while applying the desired edit. No per-video training
/// or optimization is required.
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Attention Blending + DDIM Inversion + Zero-Shot Editing
/// - Latent channels: 4
/// - Default: 24 frames at 8 FPS
/// - Supports I2V: No | T2V: Yes | V2V: Yes
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 50 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 24, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new FateZeroModel&lt;float&gt;(options: options))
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
[ResearchPaper("FateZero: Fusing Attentions for Zero-shot Text-based Video Editing", "https://arxiv.org/abs/2303.09535", Year = 2023, Authors = "Qi et al.")]
public partial class FateZeroModel<T> : VideoDiffusionModelBase<T>
{
    private const int LATENT_CHANNELS = 4;
    private const int CONTEXT_DIM = 768;
    private const int DEFAULT_NUM_FRAMES = 24;
    private const int DEFAULT_FPS = 8;

    private VideoUNetPredictor<T> _predictor;
    private TemporalVAE<T> _temporalVAE;
    private readonly IConditioningModule<T>? _conditioner;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _temporalVAE;
    /// <inheritdoc />
    public override IVAEModel<T>? TemporalVAE => _temporalVAE;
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
    /// Initializes a new instance of FateZeroModel with full customization support.
    /// </summary>
    public FateZeroModel(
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
            // The base model's noise process: scaled_linear 0.00085 to 0.012, epsilon (CompVis/stable-diffusion-v1-4 scheduler_config.json (FateZero edits Stable Diffusion 1.4)).
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, temporalVAE, seed);
    }

    [MemberNotNull(nameof(_predictor), nameof(_temporalVAE))]
    private void InitializeLayers(
        VideoUNetPredictor<T>? predictor,
        TemporalVAE<T>? temporalVAE,
        int? seed)
    {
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
        // The 3D U-Net convolves [batch, channels, frames, height, width]; latents here are frames-first.
        return SwapFrameAndChannelAxes(_predictor.PredictNoiseWithImageCondition(
            SwapFrameAndChannelAxes(latents), timestep, imageEmbedding, textConditioning: null));
    }

    /// <inheritdoc />
    /// <remarks>The 3D U-Net takes the image latent itself, added to every frame's features.</remarks>
    protected override bool ConditionsOnFirstLatentFrame => false;

    /// <inheritdoc />
    /// <remarks>Order is the serialization order, matching what the previous hand-written
    /// GetParameters concatenated: predictor, then temporal VAE.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_temporalVAE);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "FateZero",
            Version = "1.0",
            Description = "FateZero zero-shot video editing via attention blending.",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "attention-blending-zero-shot");
        metadata.SetProperty("open_source", true);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_frames", DEFAULT_NUM_FRAMES);
        return metadata;
    }
}
