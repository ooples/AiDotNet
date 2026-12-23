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
/// Kolors model — ChatGLM3-powered bilingual text-to-image model by Kwai.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kolors is Kwai's text-to-image model that uses ChatGLM3-6B as the text encoder,
/// providing strong bilingual (Chinese-English) text understanding. It builds on the
/// SDXL U-Net architecture with ChatGLM3's 4096-dim embeddings for cross-attention.
/// </para>
/// <para>
/// <b>For Beginners:</b> Kolors is like SDXL but with Chinese language understanding:
///
/// Key characteristics:
/// - ChatGLM3-6B text encoder: strong Chinese + English understanding
/// - SDXL-like U-Net backbone: proven architecture for quality
/// - 4096-dim cross-attention from ChatGLM3 embeddings
/// - Native 1024x1024 resolution
/// - Open-source with Apache 2.0 license
///
/// How Kolors works:
/// 1. Text goes through ChatGLM3-6B (6B parameter language model)
/// 2. 4096-dim embeddings provide rich text understanding
/// 3. SDXL-like U-Net denoises with cross-attention to embeddings
/// 4. VAE decodes to final image
///
/// Use Kolors when you need:
/// - Chinese text-to-image generation
/// - Open-source bilingual model
/// - SDXL-quality with multilingual support
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: SDXL U-Net with ChatGLM3-6B text encoder
/// - Text encoder: ChatGLM3-6B (4096-dim, 65024 vocab)
/// - U-Net: ~2.6B parameters
/// - Resolution: 1024x1024
/// - Latent space: 4 channels, 8x downsampling
/// - Guidance scale: 5.0-7.5 recommended
///
/// Reference: Kwai, "Kolors: Effective Training of Diffusion Model for Photorealistic
/// Text-to-Image Synthesis", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 25 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new KolorsModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Kolors: Effective Training of Diffusion Model for Photorealistic Text-to-Image Synthesis", "https://arxiv.org/abs/2407.15233", Year = 2024, Authors = "Kwai")]
public partial class KolorsModel<T> : LatentDiffusionModelBase<T>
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

    public const int DefaultWidth = 1024;
    public const int DefaultHeight = 1024;
    private const int LATENT_CHANNELS = 4;
    private const int CROSS_ATTENTION_DIM = 4096;

    /// <summary>The U-Net's cross-attention width, which encoder_hid_proj maps ChatGLM3's states to.</summary>
    private const int UNET_CROSS_ATTENTION_DIM = 2048;
    private const double DEFAULT_GUIDANCE_SCALE = 5.0;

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
    public override int LatentChannels => LATENT_CHANNELS;

    /// <inheritdoc />

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of KolorsModel with full customization support.
    /// </summary>
    public KolorsModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(),
            // Kolors-diffusers: Euler over 1100 training timesteps, scaled-linear betas 0.00085 to 0.014, epsilon.
            scheduler ?? new EulerDiscreteScheduler<T>((options ?? CreateDefaultOptions()).CreateSchedulerConfig()),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(unet, vae, seed);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_unet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        StandardVAE<T>? vae,
        int? seed)
    {
        // Kwai-Kolors/Kolors-diffusers unet: SDXL's layout (transformer_layers_per_block [1, 2, 10]) with a 2048-wide
        // cross-attention fed by encoder_hid_proj from ChatGLM3's 4096-wide states, and a text_time add-embedding of
        // input width 5632 (the 4096-wide pooled ChatGLM3 embedding plus six 256-wide Fourier embeddings).
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2],
            contextDim: UNET_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: UNetNoisePredictor<T>.SdxlTransformerLayersPerBlock,
            addEmbeddingInputDim: CROSS_ATTENTION_DIM + (SdxlAddConditions<T>.ConditionCount
                * SdxlAddConditions<T>.FourierWidth(4 * (PredictorSize.BaseChannels ?? 320))),
            encoderHidDim: CROSS_ATTENTION_DIM);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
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
        return base.GenerateFromText(
            prompt, negativePrompt, width, height,
            numInferenceSteps, guidanceScale ?? DEFAULT_GUIDANCE_SCALE, seed);
    }

    #endregion

    #region IParameterizable



    #endregion

    #region ICloneable

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Kolors",
            Version = "1.0",
            Description = "Kolors ChatGLM3-powered bilingual text-to-image model",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "sdxl-unet-chatglm3");
        metadata.SetProperty("base_model", "Kolors");
        metadata.SetProperty("text_encoder", "ChatGLM3-6B");
        metadata.SetProperty("bilingual", true);
        metadata.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_resolution", DefaultWidth);
        metadata.SetProperty("license", "Apache-2.0");

        return metadata;
    }

    #endregion

    /// <summary>
    /// Kolors' noise process (Kwai-Kolors/Kolors-diffusers): scaled-linear betas 0.00085 to 0.014 over 1100 steps, epsilon prediction.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions() => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1100,
            BetaStart = 0.00085,
            BetaEnd = 0.014,
            BetaSchedule = BetaSchedule.ScaledLinear,
            PredictionType = DiffusionPredictionType.Epsilon,
            TimestepSpacing = TimestepSpacing.Leading,
            StepsOffset = 1
        };
}
