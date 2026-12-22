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
/// Kandinsky 2.2/3.0 model for text-to-image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kandinsky is a two-stage text-to-image model developed by Sber AI and AI Forever.
/// It uses a prior model (diffusion or transformer) to map text embeddings to image embeddings,
/// then a latent diffusion decoder to generate images from those embeddings.
/// </para>
/// <para>
/// <b>For Beginners:</b> Kandinsky works in two phases, like a translator:
///
/// How Kandinsky works:
/// 1. Prior stage: Translates text embeddings (CLIP) into image embeddings
/// 2. Decoder stage: A latent diffusion model generates images conditioned on the image embeddings
///
/// Key characteristics:
/// - Two-stage pipeline: Prior → Decoder
/// - Prior: Diffusion-based mapping from text to image embedding space
/// - Decoder: U-Net latent diffusion model (similar to SD architecture)
/// - Text encoder: CLIP ViT-G/14 (1280-dim) + multilingual XLM-RoBERTa
/// - Image encoder: CLIP ViT-G/14 (used to train the prior)
/// - Native resolution: 1024x1024 (Kandinsky 3.0) or 512x512 (Kandinsky 2.2)
/// - VAE: Movq (MoVQ-GAN), 4 latent channels
///
/// Advantages:
/// - Strong multilingual support through XLM-RoBERTa
/// - Two-stage architecture allows separate optimization of text→embedding and embedding→image
/// - Good prompt adherence through CLIP-space prior
///
/// Limitations:
/// - Two-stage pipeline adds latency
/// - Smaller ecosystem than Stable Diffusion
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Prior + Latent Diffusion Decoder
/// - Prior: Diffusion transformer, maps CLIP text→image embeddings
/// - Decoder U-Net: ~1.2B parameters, 4-channel latent, channel multipliers [1, 2, 4, 4]
/// - Text encoder: CLIP ViT-G/14 (1280-dim)
/// - VAE: MoVQ-GAN, 4 latent channels, scale factor 0.18215
/// - Noise schedule: Linear beta schedule, 1000 training timesteps
///
/// Reference: Razzhigaev et al., "Kandinsky: an Improved Text-to-Image Synthesis with Image Prior and Latent Diffusion", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create with industry-standard defaults
/// var kandinsky = new KandinskyModel&lt;float&gt;();
///
/// // Generate a 1024x1024 image from text
/// var image = kandinsky.GenerateFromText(
///     prompt: "An oil painting of a Russian winter landscape",
///     negativePrompt: "blurry, deformed",
///     width: 1024,
///     height: 1024,
///     numInferenceSteps: 50,
///     guidanceScale: 4.0,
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
[ResearchPaper("Kandinsky: an Improved Text-to-Image Synthesis with Image Prior and Latent Diffusion", "https://arxiv.org/abs/2310.03502", Year = 2023, Authors = "Razzhigaev et al.")]
public partial class KandinskyModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_priorUnet);
        RegisterParameterComponent(_decoderUnet);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>
    /// Default image width for Kandinsky 3.0 generation.
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for Kandinsky 3.0 generation.
    /// </summary>
    public const int DefaultHeight = 1024;

    private const int KANDINSKY_LATENT_CHANNELS = 4;
    private const int KANDINSKY_VAE_SCALE_FACTOR = 8;

    /// <summary>
    /// Cross-attention dimension matching CLIP ViT-G/14 output (1280).
    /// </summary>
    private const int KANDINSKY_CROSS_ATTENTION_DIM = 1280;

    /// <summary>
    /// Dimension of the CLIP image embedding space for the prior.
    /// </summary>
    private const int KANDINSKY_IMAGE_EMBEDDING_DIM = 1280;

    /// <summary>
    /// Default guidance scale for Kandinsky (4.0).
    /// </summary>
    private const double KANDINSKY_DEFAULT_GUIDANCE_SCALE = 4.0;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _priorUnet;
    private UNetNoisePredictor<T> _decoderUnet;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly KandinskyVersion _version;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _decoderUnet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>ai-forever/Kandinsky-2, dataset_unclip_2_1.py: drop_text_prob = 0.5.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.5;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => KANDINSKY_LATENT_CHANNELS;

    /// <inheritdoc />

    /// <summary>
    /// Gets the prior model that maps text embeddings to image embeddings.
    /// </summary>
    public INoisePredictor<T> PriorModel => _priorUnet;

    /// <summary>
    /// Gets the model version.
    /// </summary>
    public KandinskyVersion Version => _version;

    /// <summary>
    /// Gets the cross-attention dimension (1280 for CLIP ViT-G/14).
    /// </summary>
    public int CrossAttentionDim => KANDINSKY_CROSS_ATTENTION_DIM;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of KandinskyModel with full customization support.
    /// </summary>
    /// <param name="options">
    /// Configuration options. If null, uses Kandinsky defaults: linear beta [0.0001, 0.02], 1000 timesteps.
    /// </param>
    /// <param name="scheduler">
    /// Custom noise scheduler. If null, creates a DDIM scheduler with Kandinsky settings.
    /// </param>
    /// <param name="priorUnet">
    /// Custom prior U-Net that maps text to image embeddings. If null, creates the standard prior.
    /// </param>
    /// <param name="decoderUnet">
    /// Custom decoder U-Net for latent diffusion. If null, creates the standard ~1.2B parameter decoder.
    /// </param>
    /// <param name="vae">
    /// Custom VAE (MoVQ-GAN). If null, creates the standard Kandinsky VAE.
    /// </param>
    /// <param name="conditioner">
    /// Text encoder conditioning module (typically CLIP ViT-G/14).
    /// </param>
    /// <param name="version">Model version: V2_2 or V3_0 (default: V3_0).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public KandinskyModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? priorUnet = null,
        UNetNoisePredictor<T>? decoderUnet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        KandinskyVersion version = KandinskyVersion.V3_0,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(version),
            // kandinsky-3: squared-cosine (squaredcos_cap_v2) betas; kandinsky-2-2-decoder: linear 0.00085 to 0.012.
            // Both predict epsilon and clip the sample.
            scheduler ?? new DDIMScheduler<T>((options ?? CreateDefaultOptions(version)).CreateSchedulerConfig()),
            architecture)
    {
        _conditioner = conditioner;
        _version = version;

        InitializeLayers(priorUnet, decoderUnet, vae, seed);

        SetGuidanceScale(KANDINSKY_DEFAULT_GUIDANCE_SCALE);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the prior, decoder U-Net, and MoVQ-GAN VAE layers,
    /// using custom layers from the user if provided or creating industry-standard
    /// layers from the Kandinsky paper.
    /// </summary>
    [MemberNotNull(nameof(_priorUnet), nameof(_decoderUnet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? priorUnet,
        UNetNoisePredictor<T>? decoderUnet,
        StandardVAE<T>? vae,
        int? seed)
    {
        // Prior: Diffusion model in CLIP image embedding space
        // Maps text embeddings (1280-dim) to image embeddings (1280-dim)
        _priorUnet = priorUnet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: KANDINSKY_IMAGE_EMBEDDING_DIM,
            outputChannels: KANDINSKY_IMAGE_EMBEDDING_DIM,
            baseChannels: PredictorSize.BaseChannels ?? 384,
            channelMultipliers: [1, 2, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [2, 1],
            contextDim: KANDINSKY_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        // Decoder: Latent diffusion U-Net (~1.2B parameters)
        // Generates images conditioned on image embeddings from the prior
        _decoderUnet = decoderUnet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: KANDINSKY_LATENT_CHANNELS,
            outputChannels: KANDINSKY_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 384,
            // Kandinsky 2.1 decoder U-Net (diffusers kandinsky-community/kandinsky-2-1 unet/config.json):
            // block_out_channels [384, 768, 1152, 1536], layers_per_block 3, a plain ResNet block at full resolution
            // and cross-attention at the three lower levels, i.e. downsampling factors [8, 4, 2].
            channelMultipliers: [1, 2, 3, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 3,
            attentionResolutions: [8, 4, 2],
            contextDim: KANDINSKY_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        // MoVQ-GAN: Vector-quantized GAN decoder
        // Same latent structure as SD VAE but uses vector quantization
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: KANDINSKY_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.18215,
            seed: seed);
    }

    #endregion

    #region Generation Methods

    // Kandinsky 2.2 uses 100 steps in the official README. Kandinsky 3's official
    // text-to-image pipeline defaults to 50 steps.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => _version == KandinskyVersion.V2_2 ? 100 : 50;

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
        var effectiveGuidanceScale = guidanceScale ?? KANDINSKY_DEFAULT_GUIDANCE_SCALE;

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
        var effectiveGuidanceScale = guidanceScale ?? KANDINSKY_DEFAULT_GUIDANCE_SCALE;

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
        var versionName = _version == KandinskyVersion.V2_2 ? "2.2" : "3.0";
        var metadata = new ModelMetadata<T>
        {
            Name = $"Kandinsky {versionName}",
            Version = versionName,
            Description = $"Kandinsky {versionName} two-stage text-to-image model with CLIP prior and latent diffusion decoder",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "prior-latent-diffusion");
        metadata.SetProperty("base_model", "Kandinsky 2.2");
        metadata.SetProperty("text_encoder", "CLIP ViT-G/14");
        metadata.SetProperty("cross_attention_dim", KANDINSKY_CROSS_ATTENTION_DIM);
        metadata.SetProperty("image_embedding_dim", KANDINSKY_IMAGE_EMBEDDING_DIM);
        metadata.SetProperty("latent_channels", KANDINSKY_LATENT_CHANNELS);
        metadata.SetProperty("vae_type", "MoVQ-GAN");
        metadata.SetProperty("vae_scale_factor", KANDINSKY_VAE_SCALE_FACTOR);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion

    /// <summary>
    /// The noise process of the version's checkpoint: kandinsky-community/kandinsky-3 uses squared-cosine
    /// (squaredcos_cap_v2) betas and kandinsky-2-2-decoder linear betas 0.00085 to 0.012, both over 1000 steps with
    /// epsilon prediction and sample clipping.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions(KandinskyVersion version) => version == KandinskyVersion.V2_2
        ? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.Linear,
                PredictionType = DiffusionPredictionType.Epsilon,
                ClipSample = true,
                TimestepSpacing = TimestepSpacing.Leading,
                StepsOffset = 1
            }
        : new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.SquaredCosine,
                PredictionType = DiffusionPredictionType.Epsilon,
                ClipSample = true,
                TimestepSpacing = TimestepSpacing.Leading,
                StepsOffset = 1
            };
}
