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
/// VideoCrafter 2 with improved quality and style fusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "VideoCrafter2: Overcoming Data Limitations for High-Quality Video Diffusion Models" (Tencent, 2024)</item></list></para>
/// <para><b>For Beginners:</b> VideoCrafter 2 improves on its predecessor with better visual quality and the ability to blend artistic styles into generated videos. It combines quality improvements with style transfer capabilities for creative video generation.</para>
/// <para>
/// VideoCrafter 2 improves video quality by overcoming data limitations through better data curation
/// and augmentation strategies. Uses a Video LDM architecture with factorized spatiotemporal attention
/// and CLIP text encoding. Achieves significant quality improvements over VideoCrafter 1 with
/// better temporal consistency and visual fidelity.
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Video LDM + Factorized Spatiotemporal Attention + CLIP
/// - Latent channels: 4
/// - Default: 16 frames at 8 FPS
/// - Supports I2V: Yes | T2V: Yes | V2V: No
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 50 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 16, 40, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new VideoCrafter2Model&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var video = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VideoCrafter2: Overcoming Data Limitations for High-Quality Video Diffusion Models", "https://arxiv.org/abs/2401.09047", Year = 2024, Authors = "Chen et al.")]
public partial class VideoCrafter2Model<T> : VideoDiffusionModelBase<T>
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
    private const int DEFAULT_NUM_FRAMES = 16;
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
    public override bool SupportsImageToVideo => true;
    /// <inheritdoc />
    public override bool SupportsTextToVideo => true;
    /// <inheritdoc />
    public override bool SupportsVideoToVideo => false;

    /// <summary>
    /// Initializes a new instance of VideoCrafter2Model with full customization support.
    /// </summary>
    public VideoCrafter2Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        VideoUNetPredictor<T>? predictor = null,
        TemporalVAE<T>? temporalVAE = null,
        IConditioningModule<T>? conditioner = null,
        int defaultNumFrames = DEFAULT_NUM_FRAMES,
        int defaultFPS = DEFAULT_FPS)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            // The base model's noise process: scaled_linear 0.00085 to 0.012, epsilon (VideoCrafter configs/inference_t2v_512_v2.0.yaml: linear_start 0.00085, linear_end 0.012 (LDM sqrt-linear = scaled_linear)).
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, temporalVAE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_temporalVAE))]
    private void InitializeLayers(
        VideoUNetPredictor<T>? predictor,
        TemporalVAE<T>? temporalVAE)
    {
        _predictor = predictor ?? new VideoUNetPredictor<T>(
            inputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            numHeads: PredictorSize.NumHeads ?? 8,
            contextDim: CONTEXT_DIM,
            numTemporalLayers: PredictorSize.NumTemporalLayers ?? 1);

        _temporalVAE = temporalVAE ?? new TemporalVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numTemporalLayers: VaeSize.NumTemporalLayers ?? 3,
            temporalKernelSize: 3,
            causalMode: false,
            latentScaleFactor: 0.18215);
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
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "VideoCrafter2",
            Version = "1.0",
            Description = "VideoCrafter 2 with improved quality and style fusion.",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "video-ldm-factorized");
        metadata.SetProperty("open_source", true);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_frames", DEFAULT_NUM_FRAMES);
        return metadata;
    }
}
