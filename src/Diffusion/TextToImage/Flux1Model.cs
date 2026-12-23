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
/// FLUX.1 model for high-quality text-to-image generation by Black Forest Labs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FLUX.1 is a state-of-the-art text-to-image model developed by Black Forest Labs
/// (founded by Stability AI alumni). It uses a hybrid MMDiT architecture with both
/// double-stream (joint attention) and single-stream transformer blocks, plus rectified
/// flow matching for training.
/// </para>
/// <para>
/// <b>For Beginners:</b> FLUX.1 represents the cutting edge of open text-to-image models:
///
/// How FLUX.1 works:
/// 1. Text is encoded by CLIP ViT-L/14 and T5-XXL encoders
/// 2. A hybrid MMDiT with 19 joint blocks + 38 single blocks processes tokens
/// 3. Rectified flow matching enables efficient generation
/// 4. A 16-channel VAE decodes latents to high-resolution images
///
/// Model variants:
/// - FLUX.1 [pro]: Best quality, API-only, not open-source
/// - FLUX.1 [dev]: Open-weight, guidance-distilled, non-commercial license
/// - FLUX.1 [schnell]: Fast 1-4 step generation, Apache 2.0 license
///
/// Key characteristics:
/// - 12B parameters in the transformer
/// - Hybrid architecture: 19 double-stream + 38 single-stream blocks
/// - Hidden size: 3072, 24 attention heads
/// - Dual text encoders: CLIP ViT-L/14 (768-dim) + T5-XXL (4096-dim)
/// - 16 latent channels with new VAE
/// - Rotary Position Embeddings (RoPE)
/// - Rectified flow with linear noise schedule
///
/// Advantages:
/// - State-of-the-art image quality
/// - Excellent text rendering
/// - Superior prompt adherence
/// - schnell variant: very fast (1-4 steps)
/// - dev variant: open weights for research
///
/// Limitations:
/// - Very high VRAM requirements (~24GB for dev)
/// - pro variant is API-only
/// - Newer ecosystem (fewer community tools)
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Hybrid MMDiT (double-stream + single-stream blocks)
/// - Transformer: 12B params, hidden 3072, 19 joint + 38 single layers, 24 heads
/// - Text encoder 1: CLIP ViT-L/14 (768-dim, pooled embeddings)
/// - Text encoder 2: T5-XXL (4096-dim, sequence embeddings)
/// - Context dimension: 4096 (T5 embeddings)
/// - Patch size: 2 (in latent space)
/// - VAE: 16 latent channels
/// - Training: Rectified flow matching
/// - dev: 50-step guidance-distilled
/// - schnell: 1-4 step distilled
/// - Resolution: Up to 2048x2048 (aspect-ratio aware)
///
/// Reference: Black Forest Labs, "FLUX.1 Technical Report", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create FLUX.1 dev (open-weight variant)
/// var flux = new Flux1Model&lt;float&gt;();
///
/// // Create FLUX.1 schnell for fast generation
/// var fluxSchnell = new Flux1Model&lt;float&gt;(variant: FluxVariant.Schnell);
///
/// // Generate an image
/// var image = flux.GenerateFromText(
///     prompt: "A photorealistic portrait of a woman with flowing red hair in golden light",
///     width: 1024,
///     height: 1024,
///     numInferenceSteps: 50,
///     guidanceScale: 3.5,
///     seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("FLUX.1 Technical Report", "https://blackforestlabs.ai/announcing-black-forest-labs/")]
public partial class Flux1Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_mmdit);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>
    /// Default image width for FLUX.1 (1024x1024).
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for FLUX.1 (1024x1024).
    /// </summary>
    public const int DefaultHeight = 1024;

    private const int FLUX_LATENT_CHANNELS = 16;
    private const int FLUX_HIDDEN_SIZE = 3072;
    private const int FLUX_JOINT_LAYERS = 19;
    private const int FLUX_SINGLE_LAYERS = 38;
    private const int FLUX_NUM_HEADS = 24;
    private const int FLUX_CONTEXT_DIM = 4096;
    private const double FLUX_DEV_GUIDANCE_SCALE = 3.5;
    private const double FLUX_SCHNELL_GUIDANCE_SCALE = 0.0;

    #endregion

    #region Fields

    private MMDiTNoisePredictor<T> _mmdit;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly FluxVariant _variant;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _mmdit;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <summary>FLUX.1 packs PatchSize x PatchSize latent patches (2x2 by default) into one token; resolution-dependent shifting counts those tokens, so the size comes from the predictor actually in use.</summary>
    private protected override int LatentPatchSize => _mmdit.PatchSize;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => FLUX_LATENT_CHANNELS;

    /// <inheritdoc />

    /// <summary>
    /// Gets the model variant.
    /// </summary>
    public FluxVariant Variant => _variant;

    /// <summary>
    /// Gets whether this variant supports guidance-free generation.
    /// </summary>
    public bool IsGuidanceFree => _variant == FluxVariant.Schnell;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of Flux1Model with full customization support.
    /// </summary>
    /// <param name="options">Configuration options. If null, uses FLUX rectified flow defaults.</param>
    /// <param name="scheduler">Custom noise scheduler.</param>
    /// <param name="mmdit">Custom MMDiT noise predictor.</param>
    /// <param name="vae">Custom 16-channel VAE.</param>
    /// <param name="conditioner">Dual text encoder conditioning module (CLIP + T5).</param>
    /// <param name="variant">Model variant: Dev, Schnell, or Pro (default: Dev).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public Flux1Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        MMDiTNoisePredictor<T>? mmdit = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        FluxVariant variant = FluxVariant.Dev,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 1.0,
                BetaSchedule = BetaSchedule.Linear
            },
            // Rectified-flow Euler sampling with FLUX.1's resolution-dependent shift (diffusers use_dynamic_shifting:
            // mu = calculate_shift(image_seq_len, 256, 4096, 0.5, 1.15), image_seq_len the packed 2x2 latent tokens).
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow(), useDynamicShifting: true,
                baseShift: 0.5, maxShift: 1.15, baseImageSequenceLength: 256, maxImageSequenceLength: 4096),
            architecture)
    {
        _conditioner = conditioner;
        _variant = variant;

        InitializeLayers(mmdit, vae, seed);

        var guidanceScale = variant == FluxVariant.Schnell ? FLUX_SCHNELL_GUIDANCE_SCALE : FLUX_DEV_GUIDANCE_SCALE;
        SetGuidanceScale(guidanceScale);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_mmdit), nameof(_vae))]
    private void InitializeLayers(
        MMDiTNoisePredictor<T>? mmdit,
        StandardVAE<T>? vae,
        int? seed)
    {
        // FLUX.1 uses hybrid MMDiT with both joint and single-stream blocks
        _mmdit = mmdit ?? new MMDiTNoisePredictor<T>(
            inputChannels: FLUX_LATENT_CHANNELS,
            hiddenSize: PredictorSize.HiddenSize ?? FLUX_HIDDEN_SIZE,
            numJointLayers: PredictorSize.NumLayers ?? FLUX_JOINT_LAYERS,
            numSingleLayers: PredictorSize.NumSingleLayers ?? FLUX_SINGLE_LAYERS,
            numHeads: PredictorSize.NumHeads ?? FLUX_NUM_HEADS,
            patchSize: 2,
            contextDim: FLUX_CONTEXT_DIM,
            seed: seed);

        // 16-channel VAE (same architecture as SD3)
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: FLUX_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentNormalization: PublishedLatentNormalizations.Flux1,
            seed: seed)
        {
            FormerLatentScale = 1.5305
        };
    }

    #endregion

    #region Generation Methods

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        int? seed = null)
    {
        // schnell variant uses 4 steps by default, no guidance
        var effectiveSteps = _variant == FluxVariant.Schnell && numInferenceSteps == 50
            ? 4
            : numInferenceSteps;

        var effectiveGuidanceScale = guidanceScale ??
            (_variant == FluxVariant.Schnell ? FLUX_SCHNELL_GUIDANCE_SCALE : FLUX_DEV_GUIDANCE_SCALE);

        return base.GenerateFromText(
            prompt,
            negativePrompt,
            width,
            height,
            effectiveSteps,
            effectiveGuidanceScale,
            seed);
    }

    /// <inheritdoc />
    public override Tensor<T> ImageToImage(
        Tensor<T> inputImage,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.75,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        int? seed = null)
    {
        var effectiveGuidanceScale = guidanceScale ??
            (_variant == FluxVariant.Schnell ? FLUX_SCHNELL_GUIDANCE_SCALE : FLUX_DEV_GUIDANCE_SCALE);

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
            Name = $"FLUX.1 [{_variant.ToString().ToLowerInvariant()}]",
            Version = _variant.ToString(),
            Description = $"FLUX.1 [{_variant.ToString().ToLowerInvariant()}] hybrid MMDiT with {FLUX_JOINT_LAYERS} joint + {FLUX_SINGLE_LAYERS} single blocks and rectified flow",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "hybrid-mmdit-rectified-flow");
        metadata.SetProperty("base_model", "FLUX.1");
        metadata.SetProperty("text_encoder_1", "CLIP ViT-L/14");
        metadata.SetProperty("text_encoder_2", "T5-XXL");
        metadata.SetProperty("context_dim", FLUX_CONTEXT_DIM);
        metadata.SetProperty("hidden_size", FLUX_HIDDEN_SIZE);
        metadata.SetProperty("joint_layers", FLUX_JOINT_LAYERS);
        metadata.SetProperty("single_layers", FLUX_SINGLE_LAYERS);
        metadata.SetProperty("latent_channels", FLUX_LATENT_CHANNELS);
        metadata.SetProperty("default_resolution", DefaultWidth);
        metadata.SetProperty("guidance_free", _variant == FluxVariant.Schnell);

        return metadata;
    }

    #endregion
}
