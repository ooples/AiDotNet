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
/// Hunyuan-DiT model — bilingual (Chinese-English) DiT text-to-image model by Tencent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Hunyuan-DiT is Tencent's bilingual text-to-image model that uses a DiT transformer
/// backbone with dual text encoders (CLIP + multilingual T5) for both Chinese and
/// English prompt understanding.
/// </para>
/// <para>
/// <b>For Beginners:</b> Hunyuan-DiT generates images from Chinese or English prompts:
///
/// Key characteristics:
/// - Bilingual: understands both Chinese and English prompts natively
/// - DiT backbone: transformer-based denoiser (1.5B parameters)
/// - Dual text encoders: CLIP-L/14 + mT5-XL for multilingual support
/// - Multi-resolution training with aspect ratio bucketing
/// - Human preference alignment via RLHF-like training
///
/// How Hunyuan-DiT works:
/// 1. Text goes through CLIP (visual) + mT5 (multilingual) encoders
/// 2. DiT transformer denoises with cross-attention to both embeddings
/// 3. Multi-resolution support through positional embedding interpolation
/// 4. VAE decoder produces final image
///
/// Use Hunyuan-DiT when you need:
/// - Chinese text-to-image generation
/// - Bilingual applications
/// - Open-source multilingual alternative
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: DiT-XL with dual text conditioning
/// - Parameters: ~1.5B (DiT backbone)
/// - Text encoders: CLIP ViT-L/14 (768-dim) + mT5-XL (2048-dim)
/// - Native resolution: 1024x1024
/// - Latent space: 4 channels, 8x downsampling
/// - Guidance scale: 6.0 recommended
///
/// Reference: Li et al., "Hunyuan-DiT: A Powerful Multi-Resolution Diffusion Transformer
/// with Fine-Grained Chinese Understanding", 2024
/// </para>
/// <para>
/// The starting weights are an assumption: they follow the start that the DiT paper describes,
/// because Hunyuan-DiT's paper states none and its code licence does not allow using it here.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 30 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new HunyuanDiTModel&lt;float&gt;(options: options))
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
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Hunyuan-DiT: A Powerful Multi-Resolution Diffusion Transformer with Fine-Grained Chinese Understanding", "https://arxiv.org/abs/2405.08748", Year = 2024, Authors = "Li et al.")]
public partial class HunyuanDiTModel<T> : LatentDiffusionModelBase<T>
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
    private const int CROSS_ATTENTION_DIM = 2048;
    private const double DEFAULT_GUIDANCE_SCALE = 6.0;

    #endregion

    #region Fields

    private DiTNoisePredictor<T>? _dit;
    private StandardVAE<T>? _vae;
    private readonly IConditioningModule<T>? _conditioner;
    // Seed for the deferred (lazy) init path: the constructor only eager-inits when an explicit
    // predictor/VAE is passed, so without capturing the seed the lazy EnsureInitialized() built the
    // sub-models with a null seed — dropping the requested seed and making construction non-reproducible.
    private readonly int? _seed;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor { get { EnsureInitialized(); return _dit; } }

    /// <inheritdoc />
    public override IVAEModel<T> VAE { get { EnsureInitialized(); return _vae; } }

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;



    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of HunyuanDiTModel with full customization support.
    /// </summary>
    public HunyuanDiTModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? dit = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(),
            // HunyuanDiT-v1.2-Diffusers: scaled-linear betas 0.00085 to 0.018, v-prediction.
            scheduler ?? new DPMSolverMultistepScheduler<T>((options ?? CreateDefaultOptions()).CreateSchedulerConfig()),
            architecture)
    {
        _conditioner = conditioner;
        _seed = seed;
        if (dit is not null || vae is not null)
            InitializeLayers(dit, vae, seed);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_dit), nameof(_vae))]
    private void EnsureInitialized()
    {
        if (_dit is null || _vae is null)
            InitializeLayers(null, null, _seed);
    }

    [MemberNotNull(nameof(_dit), nameof(_vae))]
    private void InitializeLayers(
        DiTNoisePredictor<T>? dit,
        StandardVAE<T>? vae,
        int? seed)
    {
        // Hunyuan-DiT-XL: 40 layers, 1408 hidden, 16 heads
        _dit = dit ?? new DiTNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS,
            hiddenSize: PredictorSize.HiddenSize ?? 1408,
            numLayers: PredictorSize.NumLayers ?? 40,
            numHeads: PredictorSize.NumHeads ?? 16,
            patchSize: 2,
            contextDim: CROSS_ATTENTION_DIM,
            seed: seed);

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
            Name = "Hunyuan-DiT",
            Version = "1.2",
            Description = "Hunyuan-DiT bilingual Chinese-English DiT text-to-image model",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "dit-xl-dual-encoder");
        metadata.SetProperty("base_model", "Hunyuan-DiT");
        metadata.SetProperty("text_encoders", "CLIP-L+mT5-XL");
        metadata.SetProperty("bilingual", true);
        metadata.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion

    /// <summary>
    /// HunyuanDiT's noise process (Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers): scaled-linear betas 0.00085 to 0.018 over 1000 steps, v-prediction.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions() => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1000,
            BetaStart = 0.00085,
            BetaEnd = 0.018,
            BetaSchedule = BetaSchedule.ScaledLinear,
            PredictionType = DiffusionPredictionType.VPrediction,
            TimestepSpacing = TimestepSpacing.Leading,
            StepsOffset = 1
        };
}
