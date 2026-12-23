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

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// Playground v2.5 model for aesthetically-focused text-to-image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Playground v2.5 is an open-source text-to-image model optimized for aesthetic quality,
/// developed by Playground AI. It achieves state-of-the-art aesthetic scores while maintaining
/// the SDXL architecture for broad compatibility.
/// </para>
/// <para>
/// <b>For Beginners:</b> Playground v2.5 focuses on making the most visually appealing images:
///
/// How Playground v2.5 works:
/// 1. Uses the same SDXL architecture (dual text encoders, U-Net)
/// 2. Trained with enhanced aesthetic filtering and human preference alignment
/// 3. Uses EDM (Elucidated Diffusion Models) training framework
/// 4. Generates high-quality 1024x1024 images with exceptional aesthetics
///
/// Key characteristics:
/// - SDXL-compatible architecture (drop-in replacement)
/// - Dual text encoders: CLIP ViT-L/14 (768-dim) + OpenCLIP ViT-bigG/14 (1280-dim)
/// - Combined cross-attention dimension: 2048
/// - Aesthetic-focused training with human preference data
/// - EDM (Elucidated Diffusion Models) noise schedule
/// - Native 1024x1024 resolution
///
/// Advantages:
/// - Superior aesthetic quality (highest scores on various benchmarks)
/// - SDXL-compatible: works with SDXL LoRAs and tools
/// - Open-source (Apache 2.0 license)
/// - Excellent for photorealistic and artistic images
///
/// Limitations:
/// - Slightly slower than standard SDXL due to larger training
/// - May over-aestheticize some outputs
/// - Fewer community fine-tunes than standard SDXL
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: SDXL-compatible U-Net with dual text encoders
/// - U-Net: ~2.6B parameters, base channels 320, multipliers [1, 2, 4]
/// - Text encoder 1: CLIP ViT-L/14 (768-dim)
/// - Text encoder 2: OpenCLIP ViT-bigG/14 (1280-dim)
/// - Combined context: 2048-dim (768 + 1280)
/// - VAE: SDXL VAE, 4 latent channels, scale factor 0.13025
/// - Training: EDM framework with aesthetic optimization
/// - Resolution: 1024x1024
///
/// Reference: Li et al., "Playground v2.5: Three Insights towards Enhancing Aesthetic Quality in Text-to-Image Generation", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Playground v2.5 for aesthetic generation
/// var playground = new PlaygroundV25Model&lt;float&gt;();
///
/// // Generate a high-quality 1024x1024 image
/// var image = playground.GenerateFromText(
///     prompt: "A serene Japanese garden with cherry blossoms and a stone bridge",
///     negativePrompt: "blurry, low quality, distorted",
///     width: 1024,
///     height: 1024,
///     numInferenceSteps: 50,
///     guidanceScale: 3.0,
///     seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Playground v2.5: Three Insights towards Enhancing Aesthetic Quality in Text-to-Image Generation", "https://arxiv.org/abs/2402.17245", Year = 2024, Authors = "Li et al.")]
public partial class PlaygroundV25Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>
    /// Default image width for Playground v2.5 (1024x1024).
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for Playground v2.5 (1024x1024).
    /// </summary>
    public const int DefaultHeight = 1024;

    private const int PG_LATENT_CHANNELS = 4;

    /// <summary>
    /// Combined cross-attention dimension (CLIP 768 + OpenCLIP 1280 = 2048).
    /// </summary>
    private const int PG_CROSS_ATTENTION_DIM = 2048;

    /// <summary>
    /// Default guidance scale for Playground v2.5 (3.0, lower than SDXL).
    /// </summary>
    private const double PG_DEFAULT_GUIDANCE_SCALE = 3.0;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>Our choice: the model samples with guidance, and no published rate was found.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.1;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => PG_LATENT_CHANNELS;

    /// <summary>
    /// Counts the flat-API parameter surface (predictor + VAE). The
    /// trainable <c>_conditioner</c> is intentionally excluded here
    /// because <see cref="GetParameters"/> / <see cref="SetParameters"/>
    /// move only that surface — flat <see cref="Vector{T}"/> is
    /// int-bounded and a foundation-scale text encoder would push the
    /// round-trip past <see cref="int.MaxValue"/>. Callers that need
    /// the full count (including conditioner) walk
    /// <see cref="LatentDiffusionModelBase{T}.GetParameterChunks"/>,
    /// which streams predictor + VAE + conditioner per-tensor and
    /// accumulates length in <see cref="long"/>.
    /// </summary>

    /// <summary>
    /// Gets the cross-attention dimension (2048 for dual text encoders).
    /// </summary>
    public int CrossAttentionDim => PG_CROSS_ATTENTION_DIM;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of PlaygroundV25Model with full customization support.
    /// </summary>
    /// <param name="options">
    /// Configuration options. If null, uses Playground v2.5 defaults with EDM schedule.
    /// </param>
    /// <param name="scheduler">
    /// Custom noise scheduler. If null, creates the checkpoint's EDM DPM-Solver++ (2M) scheduler.
    /// </param>
    /// <param name="unet">
    /// Custom U-Net. If null, creates the standard SDXL-architecture U-Net.
    /// </param>
    /// <param name="vae">
    /// Custom VAE. If null, creates the standard SDXL VAE.
    /// </param>
    /// <param name="conditioner">
    /// Dual text encoder conditioning module.
    /// </param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public PlaygroundV25Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            // playgroundai/playground-v2.5-1024px-aesthetic scheduler_config.json: EDMDPMSolverMultistepScheduler,
            // dpmsolver++ 2M midpoint, epsilon, sigma 0.002-80, sigma_data 0.5, rho 7, final sigma 0.
            scheduler ?? new EDMDPMSolverMultistepScheduler<T>(
                SchedulerConfig<T>.CreateStableDiffusion(),
                sigmaMin: 0.002, sigmaMax: 80.0, sigmaData: 0.5, rho: 7.0, solverOrder: 2),
            architecture)
    {
        _conditioner = conditioner;

        InitializeLayers(unet, vae, seed);

        SetGuidanceScale(PG_DEFAULT_GUIDANCE_SCALE);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the U-Net and VAE layers following SDXL architecture,
    /// using custom layers from the user if provided or creating industry-standard
    /// layers from the Playground v2.5 paper.
    /// </summary>
    [MemberNotNull(nameof(_unet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        StandardVAE<T>? vae,
        int? seed)
    {
        // SDXL-architecture U-Net (~2.6B parameters)
        // Uses dual text encoder conditioning (2048-dim combined)
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: PG_LATENT_CHANNELS,
            outputChannels: PG_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2],
            contextDim: PG_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: UNetNoisePredictor<T>.SdxlTransformerLayersPerBlock,
            addEmbeddingInputDim: UNetNoisePredictor<T>.SdxlAddEmbeddingInputDimFor(PredictorSize.BaseChannels ?? 320));

        // SDXL VAE (slightly different scale factor: 0.13025)
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: PG_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.13025,
            seed: seed);
    }

    #endregion

    #region Generation Methods

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var effectiveGuidanceScale = guidanceScale ?? PG_DEFAULT_GUIDANCE_SCALE;

        return base.GenerateFromText(
            prompt,
            negativePrompt,
            width,
            height,
            numInferenceSteps,
            effectiveGuidanceScale,
            seed);
    }

    /// <inheritdoc />
    public override Tensor<T> ImageToImage(
        Tensor<T> inputImage,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.75,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var effectiveGuidanceScale = guidanceScale ?? PG_DEFAULT_GUIDANCE_SCALE;

        return base.ImageToImage(
            inputImage,
            prompt,
            negativePrompt,
            strength,
            numInferenceSteps,
            effectiveGuidanceScale,
            seed);
    }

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
            Name = "Playground v2.5",
            Version = "2.5",
            Description = "Playground v2.5 aesthetic-optimized text-to-image model with SDXL architecture and EDM training",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "sdxl-edm-latent-diffusion");
        metadata.SetProperty("base_model", "Playground v2.5");
        metadata.SetProperty("text_encoder_1", "CLIP ViT-L/14");
        metadata.SetProperty("text_encoder_2", "OpenCLIP ViT-bigG/14");
        metadata.SetProperty("cross_attention_dim", PG_CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", PG_LATENT_CHANNELS);
        metadata.SetProperty("training_framework", "EDM");
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion
}
