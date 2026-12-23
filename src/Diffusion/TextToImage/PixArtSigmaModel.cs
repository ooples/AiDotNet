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
/// PixArt-Sigma model for high-resolution text-to-image generation with improved quality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PixArt-Sigma is the successor to PixArt-Alpha, featuring improved training data quality,
/// higher native resolution support (up to 4K), and better aesthetic quality. It maintains
/// the efficient DiT architecture while achieving quality comparable to SDXL and DALL-E 3.
/// </para>
/// <para>
/// <b>For Beginners:</b> PixArt-Sigma is an upgraded version of PixArt-Alpha:
///
/// Key improvements over PixArt-Alpha:
/// - Higher native resolution: supports up to 4096x4096
/// - Better image quality from improved training data
/// - Flexible aspect ratios via bucket training
/// - Still very efficient (DiT-based, much faster than U-Net models)
///
/// How PixArt-Sigma works:
/// 1. Text goes through T5-XXL encoder (4096-dim)
/// 2. DiT transformer blocks denoise the latent with cross-attention to text
/// 3. Trained on high-quality curated datasets with better captions
/// 4. VAE decodes to final high-resolution image
///
/// Use PixArt-Sigma when you need:
/// - High-resolution output (up to 4K)
/// - Fast generation on limited hardware
/// - Good quality with flexible aspect ratios
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: DiT (Diffusion Transformer) with T5-XXL text encoder
/// - Parameters: ~600M (DiT-XL/2)
/// - Text encoder: T5-XXL (4096-dim embeddings)
/// - Native resolution: up to 4096x4096
/// - Latent space: 4 channels, 8x downsampling
/// - Scheduler: DPM-Solver with 20 steps recommended
///
/// Reference: Chen et al., "PixArt-Sigma: Weak-to-Strong Training of Diffusion Transformer
/// for 4K Text-to-Image Generation", ECCV 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 20 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 256, 256 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new PixArtSigmaModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("PixArt-Sigma: Weak-to-Strong Training of Diffusion Transformer for 4K Text-to-Image Generation", "https://arxiv.org/abs/2403.04692", Year = 2024, Authors = "Chen et al.")]
public partial class PixArtSigmaModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_dit);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    public const int DefaultWidth = 1024;
    public const int DefaultHeight = 1024;
    private const int LATENT_CHANNELS = 4;
    private const int CROSS_ATTENTION_DIM = 4096;
    private const double DEFAULT_GUIDANCE_SCALE = 4.5;

    #endregion

    #region Fields

    private DiTNoisePredictor<T> _dit;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _dit;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>PixArt-alpha/PixArt-sigma, PixArt_xl2_internal.py: class_dropout_prob = 0.1.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.1;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    /// <inheritdoc />

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of PixArtSigmaModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options. If null, uses PixArt-Sigma defaults.</param>
    /// <param name="scheduler">Custom noise scheduler. If null, creates a DPM++ 2M scheduler.</param>
    /// <param name="dit">Custom DiT noise predictor. If null, creates the standard DiT-XL/2.</param>
    /// <param name="vae">Custom VAE. If null, creates the standard SDXL VAE.</param>
    /// <param name="conditioner">Text encoder conditioning module.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public PixArtSigmaModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? dit = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(),
            // The scheduler samples the noise process of the options (PixArt-Sigma-XL-2-1024-MS: DPM-Solver++ 2M,
            // linear betas 0.0001 to 0.02, epsilon).
            scheduler ?? new DPMSolverMultistepScheduler<T>((options ?? CreateDefaultOptions()).CreateSchedulerConfig()),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(dit, vae, seed);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_dit), nameof(_vae))]
    private void InitializeLayers(
        DiTNoisePredictor<T>? dit,
        StandardVAE<T>? vae,
        int? seed)
    {
        // DiT-XL/2: 28 layers, 1152 hidden, 16 heads
        // Zero start of PixArt-sigma's PixArtMS.py: initialize.
        _dit = dit ?? new DiTNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS,
            hiddenSize: PredictorSize.HiddenSize ?? 1152,
            numLayers: PredictorSize.NumLayers ?? 28,
            numHeads: PredictorSize.NumHeads ?? 16,
            patchSize: 2,
            contextDim: CROSS_ATTENTION_DIM,
            seed: seed) { ZeroStart = DiTZeroStart.Output | DiTZeroStart.CrossAttention };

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

    // diffusers' PixArtSigmaPipeline default.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 20;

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
            Name = "PixArt-Sigma",
            Version = "1.0",
            Description = "PixArt-Sigma DiT-based text-to-image model with 4K resolution support",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "dit-xl-2");
        metadata.SetProperty("base_model", "PixArt-Sigma");
        metadata.SetProperty("text_encoder", "T5-XXL");
        metadata.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_resolution", DefaultWidth);
        metadata.SetProperty("max_resolution", 4096);

        return metadata;
    }

    #endregion

    /// <summary>
    /// PixArt-Sigma's noise process (PixArt-alpha/PixArt-Sigma-XL-2-1024-MS): linear betas 0.0001 to 0.02 over 1000 steps, epsilon prediction.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions() => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1000,
            BetaStart = 0.0001,
            BetaEnd = 0.02,
            BetaSchedule = BetaSchedule.Linear,
            PredictionType = DiffusionPredictionType.Epsilon,
            TimestepSpacing = TimestepSpacing.Linspace
        };
}
