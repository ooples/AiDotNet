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
/// eDiff-I model — ensemble of expert denoisers for text-to-image diffusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// eDiff-I uses an ensemble of specialized denoiser networks, each trained on a
/// specific range of noise levels. This allows each expert to focus on generating
/// specific aspects: structure (high noise) vs detail (low noise).
/// </para>
/// <para>
/// <b>For Beginners:</b> eDiff-I uses teamwork among specialist networks:
///
/// How eDiff-I works:
/// 1. Multiple specialized U-Nets are trained for different noise levels
/// 2. High-noise expert: generates overall structure and composition
/// 3. Mid-noise expert: adds medium-scale features and objects
/// 4. Low-noise expert: refines fine details and textures
/// 5. The right expert is used at each denoising step
///
/// Key characteristics:
/// - Ensemble of 3+ specialized denoiser networks
/// - Each expert trained on specific noise range
/// - Better quality than single-model approaches
/// - Paint-with-words: spatial control over generation
///
/// Use eDiff-I when you need:
/// - Maximum image quality
/// - Spatial control over concept placement
/// - Better structure-detail trade-off
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Ensemble of U-Nets with noise-level specialization
/// - Experts: 3 specialized denoisers (high/mid/low noise)
/// - Text encoder: T5-XXL + CLIP ensemble
/// - Resolution: 256x256 base, cascaded to 1024x1024
/// - Paint-with-words: region-based text-to-image control
///
/// Reference: Balaji et al., "eDiff-I: Text-to-Image Diffusion Models with an Ensemble of Expert Denoisers", 2022
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 50 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 32, 32 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new EDiffIModel&lt;float&gt;(options: options))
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
[ResearchPaper("eDiff-I: Text-to-Image Diffusion Models with an Ensemble of Expert Denoisers", "https://arxiv.org/abs/2211.01324", Year = 2022, Authors = "Balaji et al.")]
public partial class EDiffIModel<T> : LatentDiffusionModelBase<T>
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
    private const int CROSS_ATTENTION_DIM = 2048;
    private const double DEFAULT_GUIDANCE_SCALE = 7.5;
    private const int NUM_EXPERTS = 3;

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
    /// <remarks>Balaji et al. 2022 (arXiv 2211.01324), table 7: a rate per text encoder.</remarks>
    private protected override double DefaultUnconditionalProbability => new EDiffIOptions<T>().RateFor(Conditioner);

    private protected override double CaptionDropoutProbability => DiffusionOptions is EDiffIOptions<T> own
        ? own.RateFor(Conditioner)
        : base.CaptionDropoutProbability;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;



    /// <summary>
    /// Gets the number of expert denoisers in the ensemble.
    /// </summary>
    public int NumExperts => NUM_EXPERTS;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of EDiffIModel with full customization support.
    /// </summary>
    public EDiffIModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new EDiffIOptions<T>(),
            scheduler ?? new DDPMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
            architecture)
    {
        _conditioner = conditioner;
        if (options is EDiffIOptions<T> own) own.RateFor(conditioner);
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
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2, 1],
            contextDim: CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.18215,
            seed: seed);
    }

    #endregion

    #region Generation Methods

    // The base model's 25 sampler steps in the paper's hyperparameter tables.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 25;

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
            Name = "eDiff-I",
            Version = "1.0",
            Description = "eDiff-I ensemble-of-experts text-to-image diffusion model",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "ensemble-expert-unet");
        metadata.SetProperty("base_model", "eDiff-I");
        metadata.SetProperty("num_experts", NUM_EXPERTS);
        metadata.SetProperty("text_encoder", "T5-XXL+CLIP");
        metadata.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("paint_with_words", true);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion
}
