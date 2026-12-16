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
/// Stable Cascade (Würstchen v3) model for high-resolution text-to-image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Stable Cascade is a three-stage cascaded latent diffusion model developed by Stability AI,
/// based on the Würstchen architecture. It achieves extreme compression (42:1 spatial ratio)
/// allowing fast, high-quality 1024x1024 generation with lower compute requirements.
/// </para>
/// <para>
/// <b>For Beginners:</b> Stable Cascade generates images in three stages, like a relay race:
///
/// How Stable Cascade works:
/// 1. Stage C (Prior): Generates a tiny 24x24 latent from your text prompt
/// 2. Stage B (Decoder): Expands the 24x24 latent to a 256x256 latent
/// 3. Stage A (VQGAN): Decodes the 256x256 latent to a full 1024x1024 image
///
/// Key characteristics:
/// - Three-stage cascade: Stage C (prior) → Stage B (decoder) → Stage A (VQGAN)
/// - Extreme compression: 42:1 spatial ratio (vs 8:1 for SD 1.5)
/// - Stage C operates in a very small 24×24 latent space (24 channels)
/// - Stage B: ~700M parameters, denoising diffusion
/// - Stage A: VQGAN decoder (frozen, non-diffusion)
/// - Text encoder: CLIP ViT-G/14 (1280-dim embeddings)
/// - Native resolution: 1024x1024
///
/// Advantages over Stable Diffusion:
/// - Much faster training and inference due to extreme compression
/// - Lower VRAM requirements for training
/// - Native 1024x1024 without quality degradation
/// - Better text-image alignment
///
/// Limitations:
/// - Smaller community ecosystem than SD 1.5/SDXL
/// - Three-stage pipeline is more complex to customize
/// - Fewer fine-tuned models available
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Three-stage cascaded latent diffusion
/// - Stage C: Würstchen prior, 1B parameters, 24-channel 24×24 latent
/// - Stage B: Würstchen decoder, ~700M parameters, 4-channel 256×256 latent
/// - Stage A: VQGAN (EfficientNet-based), frozen during training
/// - Text encoder: CLIP ViT-G/14 (1280-dim, 77 max tokens)
/// - Compression ratio: 42:1 spatial (1024→24)
/// - Noise schedule: Linear beta, 1000 training timesteps
/// - Prediction type: Epsilon prediction
///
/// Reference: Pernias et al., "Würstchen: An Efficient Architecture for Large-Scale Text-to-Image Diffusion Models", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create with industry-standard defaults
/// var cascade = new StableCascadeModel&lt;float&gt;();
///
/// // Generate a 1024x1024 image from text
/// var image = cascade.GenerateFromText(
///     prompt: "A majestic castle on a cliff overlooking the sea",
///     negativePrompt: "blurry, low quality",
///     width: 1024,
///     height: 1024,
///     numInferenceSteps: 30,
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
[ResearchPaper("Wuerstchen: An Efficient Architecture for Large-Scale Text-to-Image Diffusion Models", "https://arxiv.org/abs/2306.00637", Year = 2023, Authors = "Pernias et al.")]
public partial class StableCascadeModel<T> : LatentDiffusionModelBase<T>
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
    /// Default image width for Stable Cascade generation.
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for Stable Cascade generation.
    /// </summary>
    public const int DefaultHeight = 1024;

    private const int CASCADE_LATENT_CHANNELS = 24;
    private const int CASCADE_STAGE_B_LATENT_CHANNELS = 4;

    /// <summary>
    /// Denoising steps of the Stage B decoder (diffusers' <c>StableCascadeDecoderPipeline</c> default).
    /// </summary>
    private const int CASCADE_STAGE_B_STEPS = 10;
    private const int CASCADE_VAE_SCALE_FACTOR = 42;

    /// <summary>
    /// Cross-attention dimension matching CLIP ViT-G/14 output (1280).
    /// </summary>
    private const int CASCADE_CROSS_ATTENTION_DIM = 1280;

    /// <summary>
    /// Default guidance scale for Stable Cascade (4.0, lower than SD due to better alignment).
    /// </summary>
    private const double CASCADE_DEFAULT_GUIDANCE_SCALE = 4.0;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _priorUnet;
    private UNetNoisePredictor<T> _decoderUnet;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _priorUnet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => CASCADE_LATENT_CHANNELS;

    /// <inheritdoc />

    /// <summary>
    /// Gets the Stage B decoder noise predictor.
    /// </summary>
    public INoisePredictor<T> DecoderNoisePredictor => _decoderUnet;

    /// <summary>
    /// Gets the cross-attention dimension (1280 for CLIP ViT-G/14).
    /// </summary>
    public int CrossAttentionDim => CASCADE_CROSS_ATTENTION_DIM;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of StableCascadeModel with full customization support.
    /// </summary>
    /// <param name="options">
    /// Configuration options. If null, uses Stable Cascade defaults: linear beta [0.0001, 0.02], 1000 timesteps.
    /// </param>
    /// <param name="scheduler">
    /// Custom noise scheduler. If null, creates a DDIM scheduler with Stable Cascade settings.
    /// </param>
    /// <param name="priorUnet">
    /// Custom Stage C prior U-Net. If null, creates the standard ~1B parameter prior.
    /// </param>
    /// <param name="decoderUnet">
    /// Custom Stage B decoder U-Net. If null, creates the standard ~700M parameter decoder.
    /// It takes 28 input channels (the 4-channel Stage B latent with the 24-channel Stage C latent concatenated)
    /// and predicts 4.
    /// </param>
    /// <param name="vae">
    /// Custom Stage A VQGAN/VAE. If null, creates the standard Stable Cascade VQGAN.
    /// </param>
    /// <param name="conditioner">
    /// Text encoder conditioning module (typically CLIP ViT-G/14).
    /// </param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public StableCascadeModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? priorUnet = null,
        UNetNoisePredictor<T>? decoderUnet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _conditioner = conditioner;

        InitializeLayers(priorUnet, decoderUnet, vae, seed);

        SetGuidanceScale(CASCADE_DEFAULT_GUIDANCE_SCALE);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the Stage C prior, Stage B decoder, and Stage A VQGAN layers,
    /// using custom layers from the user if provided or creating industry-standard
    /// layers from the Würstchen paper.
    /// </summary>
    [MemberNotNull(nameof(_priorUnet), nameof(_decoderUnet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? priorUnet,
        UNetNoisePredictor<T>? decoderUnet,
        StandardVAE<T>? vae,
        int? seed)
    {
        // Stage C: Prior U-Net (~1B parameters)
        // Generates 24-channel 24×24 latent from text conditioning
        _priorUnet = priorUnet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: CASCADE_LATENT_CHANNELS,
            outputChannels: CASCADE_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 384,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 3,
            attentionResolutions: [4, 2, 1],
            contextDim: CASCADE_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        // Stage B: Decoder U-Net (~700M parameters)
        // Denoises the 4-channel Stage A latent conditioned on the Stage C latent, which is concatenated
        // to its input channels (4 + 24 in, 4 out).
        _decoderUnet = decoderUnet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: CASCADE_STAGE_B_LATENT_CHANNELS + CASCADE_LATENT_CHANNELS,
            outputChannels: CASCADE_STAGE_B_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2, 1],
            contextDim: CASCADE_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        // Stage A: VQGAN decoder (frozen during training)
        // Decodes 4-channel 256×256 latent to 1024×1024 image
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: CASCADE_STAGE_B_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.3611,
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
        int numInferenceSteps = 30,
        double? guidanceScale = null,
        int? seed = null)
    {
        var effectiveGuidanceScale = guidanceScale ?? CASCADE_DEFAULT_GUIDANCE_SCALE;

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
        int numInferenceSteps = 30,
        double? guidanceScale = null,
        int? seed = null)
    {
        var effectiveGuidanceScale = guidanceScale ?? CASCADE_DEFAULT_GUIDANCE_SCALE;

        return base.ImageToImage(
            inputImage,
            prompt,
            negativePrompt,
            strength,
            numInferenceSteps,
            effectiveGuidanceScale,
            seed);
    }

    /// <summary>
    /// Decodes a latent to pixels through the cascade: a Stage C latent (24 channels) first runs through the
    /// Stage B decoder, whose 4-channel latent the Stage A VAE decodes; a Stage B latent (4 channels) goes to
    /// the VAE directly.
    /// </summary>
    /// <param name="latent">A Stage C latent [batch, 24, h, w] or a Stage B latent [batch, 4, h, w].</param>
    /// <returns>The decoded image.</returns>
    /// <remarks>
    /// Stage B samples a [batch, 4, h, w] latent from noise with the model's scheduler
    /// (<c>CASCADE_STAGE_B_STEPS</c> steps, as diffusers' <c>StableCascadeDecoderPipeline</c>), the decoder
    /// U-Net reading the Stage C latent concatenated to its input. The Stage B noise is seeded from the Stage C
    /// latent itself, so a seeded generation stays reproducible on every generation path.
    /// </remarks>
    public override Tensor<T> DecodeFromLatent(Tensor<T> latent)
    {
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        if (latent.Rank != 4 || latent.Shape[1] != CASCADE_LATENT_CHANNELS)
            return base.DecodeFromLatent(latent);

        var prior = latent;
        int[] stageBShape = { prior.Shape[0], CASCADE_STAGE_B_LATENT_CHANNELS, prior.Shape[2], prior.Shape[3] };
        var stageB = GenerateConditioned(stageBShape, CASCADE_STAGE_B_STEPS, StageBSeed(prior), standardNoise: null,
            (sample, timestep) => _decoderUnet.PredictNoise(
                Engine.TensorConcatenate(new[] { sample, prior }, axis: 1), timestep, null));
        return base.DecodeFromLatent(stageB);
    }

    /// <summary>
    /// A deterministic seed for the Stage B noise, read off the Stage C latent (its sum and sum of squares).
    /// </summary>
    private int StageBSeed(Tensor<T> prior)
    {
        double sum = NumOps.ToDouble(Engine.TensorSum(prior));
        double sumOfSquares = NumOps.ToDouble(Engine.TensorSum(Engine.TensorSquare(prior)));
        unchecked
        {
            long bits = BitConverter.DoubleToInt64Bits(sum) * 31 + BitConverter.DoubleToInt64Bits(sumOfSquares);
            return (int)(bits ^ (bits >> 32)) & int.MaxValue;
        }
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
            Name = "Stable Cascade",
            Version = "1.0",
            Description = "Stable Cascade (Würstchen v3) three-stage cascaded latent diffusion model with extreme 42:1 compression",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "cascaded-latent-diffusion");
        metadata.SetProperty("base_model", "Stable Cascade");
        metadata.SetProperty("text_encoder", "CLIP ViT-G/14");
        metadata.SetProperty("cross_attention_dim", CASCADE_CROSS_ATTENTION_DIM);
        metadata.SetProperty("prior_latent_channels", CASCADE_LATENT_CHANNELS);
        metadata.SetProperty("decoder_latent_channels", CASCADE_STAGE_B_LATENT_CHANNELS);
        metadata.SetProperty("compression_ratio", CASCADE_VAE_SCALE_FACTOR);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion
}
