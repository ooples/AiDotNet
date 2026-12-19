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
/// CogVideo/CogVideoX model for text-to-video and image-to-video generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CogVideoX is a large-scale text-to-video generation model developed by Zhipu AI / THUDM.
/// It uses a 3D causal VAE and a transformer-based architecture for generating coherent video.
/// </para>
/// <para>
/// <b>For Beginners:</b> CogVideoX generates videos from text descriptions:
///
/// How CogVideoX works:
/// 1. Text is encoded by a T5 text encoder
/// 2. A 3D causal VAE encodes/decodes video in compressed latent space
/// 3. A diffusion transformer (DiT) denoises the video latents
/// 4. The 3D VAE decodes latents back to video frames
///
/// Key characteristics:
/// - 3D causal VAE for temporal compression (4x temporal, 8x spatial)
/// - Expert transformer blocks with adaptive layer norm
/// - T5 text encoder for text understanding
/// - CogVideoX-2B: 2B parameters, 480p output
/// - CogVideoX-5B: 5B parameters, 720p output
/// - 49 frames at 8 FPS (~6 seconds)
///
/// Advantages:
/// - Open-source with permissive license
/// - Strong temporal coherence
/// - Good prompt adherence
/// - Efficient 3D VAE compression
///
/// Limitations:
/// - Generation is slow (~minutes per video)
/// - Requires significant VRAM
/// - Limited to short clips
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: 3D Causal VAE + Diffusion Transformer
/// - CogVideoX-2B: 2B parameters, 480×720
/// - CogVideoX-5B: 5B parameters, 480×720
/// - 3D Causal VAE: 4x temporal + 8x spatial compression, 16 latent channels
/// - Text encoder: T5-XXL (4096-dim)
/// - Frames: 49 at 8 FPS
/// - Noise schedule: Scaled linear, 1000 training timesteps
///
/// Reference: Hong et al., "CogVideo: Large-scale Pretraining for Text-to-Video Generation via Transformers", ICLR 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var cogvideo = new CogVideoModel&lt;float&gt;();
/// var video = cogvideo.GenerateFromText(
///     prompt: "A cat playing piano",
///     numFrames: 49,
///     fps: 8,
///     numInferenceSteps: 50,
///     guidanceScale: 6.0,
///     seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("CogVideo: Large-scale Pretraining for Text-to-Video Generation via Transformers", "https://arxiv.org/abs/2205.15868", Year = 2023, Authors = "Hong et al.")]
public partial class CogVideoModel<T> : VideoDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_videoUnet);
        RegisterParameterComponent(_temporalVae);
    }

    #region Constants

    public const int DefaultWidth = 720;
    public const int DefaultHeight = 480;

    private const int COG_LATENT_CHANNELS = 16;
    private const int COG_CROSS_ATTENTION_DIM = 4096;
    private const double COG_DEFAULT_GUIDANCE_SCALE = 6.0;

    #endregion

    #region Fields

    private VideoUNetPredictor<T> _videoUnet;
    private Causal3DVAE<T> _temporalVae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly string _variant;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _videoUnet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _temporalVae;

    /// <inheritdoc />
    public override IVAEModel<T>? TemporalVAE => _temporalVae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => COG_LATENT_CHANNELS;

    /// <inheritdoc />
    public override bool SupportsImageToVideo => true;

    /// <inheritdoc />
    public override bool SupportsTextToVideo => true;

    /// <inheritdoc />
    public override bool SupportsVideoToVideo => _conditioner != null;

    /// <inheritdoc />

    /// <summary>
    /// Gets the model variant ("2B" or "5B").
    /// </summary>
    public string Variant => _variant;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of CogVideoModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options. If null, uses CogVideoX defaults.</param>
    /// <param name="scheduler">Custom noise scheduler.</param>
    /// <param name="videoUnet">Custom video U-Net/transformer predictor.</param>
    /// <param name="temporalVae">
    /// Custom 3D causal VAE. Defaults to CogVideoX's (16 latent channels, 8x spatial and 4x temporal compression),
    /// which decodes clips of 1, 8k or 8k + 1 frames: 49 frames are generated from 13 latent frames, and a 5-frame
    /// request is rejected naming 1 or 8. A custom VAE with another temporal compression has its own valid lengths.
    /// </param>
    /// <param name="conditioner">Text encoder conditioning module (typically T5-XXL).</param>
    /// <param name="variant">Model variant: "2B" or "5B" (default: "5B").</param>
    /// <param name="defaultNumFrames">Default number of frames (default: 49).</param>
    /// <param name="defaultFPS">Default FPS (default: 8).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public CogVideoModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        VideoUNetPredictor<T>? videoUnet = null,
        Causal3DVAE<T>? temporalVae = null,
        IConditioningModule<T>? conditioner = null,
        string variant = "5B",
        int defaultNumFrames = 49,
        int defaultFPS = 8,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(variant),
            scheduler ?? new DDIMScheduler<T>((options ?? CreateDefaultOptions(variant)).CreateSchedulerConfig(setAlphaToOne: true)),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _conditioner = conditioner;
        _variant = variant;

        InitializeLayers(videoUnet, temporalVae, seed);

        SetGuidanceScale(COG_DEFAULT_GUIDANCE_SCALE);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_videoUnet), nameof(_temporalVae))]
    private void InitializeLayers(
        VideoUNetPredictor<T>? videoUnet,
        Causal3DVAE<T>? temporalVae,
        int? seed)
    {
        var baseChannels = _variant == "5B" ? 384 : 320;

        _videoUnet = videoUnet ?? new VideoUNetPredictor<T>(
            inputChannels: COG_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? baseChannels,
            contextDim: COG_CROSS_ATTENTION_DIM,
            numTemporalLayers: PredictorSize.NumTemporalLayers ?? 2,
            seed: seed,
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            numHeads: PredictorSize.NumHeads ?? 8);

        // CogVideoX's 3D causal VAE (Yang et al. 2024, section 2.1): 8x8 spatial and 4x temporal compression into
        // 16 channels, the first frame kept on its own, so 49 frames are 13 latent frames.
        _temporalVae = temporalVae ?? new Causal3DVAE<T>(
            inputChannels: 3,
            latentChannels: COG_LATENT_CHANNELS,
            layersPerBlock: VaeSize.NumResBlocksPerLevel ?? 3,
            temporalCompression: 4,
            seed: seed,
            baseChannels: VaeSize.BaseChannels);
    }

    #endregion

    #region Video Noise Prediction

    /// <inheritdoc />
    protected override Tensor<T> PredictVideoNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> motionEmbedding)
    {
        // The 3D U-Net convolves [batch, channels, frames, height, width]; latents here are frames-first.
        return SwapFrameAndChannelAxes(_videoUnet.PredictNoiseWithImageCondition(
            SwapFrameAndChannelAxes(latents), timestep, imageEmbedding, textConditioning: null));
    }

    /// <inheritdoc />
    /// <remarks>The 3D U-Net takes the image latent itself, added to every frame's features.</remarks>
    protected override bool ConditionsOnFirstLatentFrame => false;

    #endregion

    #region IParameterizable Implementation



    #endregion

    #region ICloneable Implementation

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = $"CogVideoX-{_variant}",
            Version = _variant,
            Description = $"CogVideoX-{_variant} text-to-video model with 3D causal VAE and diffusion transformer",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "3d-causal-vae-dit");
        metadata.SetProperty("text_encoder", "T5-XXL");
        metadata.SetProperty("cross_attention_dim", COG_CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", COG_LATENT_CHANNELS);
        metadata.SetProperty("default_frames", DefaultNumFrames);
        metadata.SetProperty("default_fps", DefaultFPS);
        metadata.SetProperty("resolution", $"{DefaultHeight}x{DefaultWidth}");

        return metadata;
    }

    #endregion

    /// <summary>
    /// The checkpoint's noise process (THUDM/CogVideoX-2b and -5b: CogVideoXDDIMScheduler, VP scaled_linear 0.00085 to 0.012 with v-prediction, zero terminal SNR, trailing spacing). Its sampler also sets set_alpha_to_one, which the default scheduler configures.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions(string variant) => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1000,
            BetaStart = 0.00085,
            BetaEnd = 0.012,
            BetaSchedule = BetaSchedule.ScaledLinear,
            PredictionType = DiffusionPredictionType.VPrediction,
            TimestepSpacing = TimestepSpacing.Trailing,
            RescaleBetasZeroSnr = true,
            // THUDM/CogVideoX-2b: snr_shift_scale 3.0; CogVideoX-5b: 1.0.
            SnrShiftScale = variant == "2B" ? 3.0 : 1.0
        };
}
