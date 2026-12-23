using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// CogView-4 model for bilingual text-to-image generation by Zhipu AI.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CogView-4 uses a Scalable Interpolant Transformer (SiT) architecture with relay diffusion
/// for high-resolution image generation. It features bilingual Chinese-English text understanding
/// through a GLM-based text encoder, providing strong comprehension of both languages and
/// Asian cultural contexts.
/// </para>
/// <para>
/// <b>For Beginners:</b> CogView-4 is a model from Zhipu AI (Tsinghua University spinoff) that
/// understands both Chinese and English prompts equally well.
///
/// How CogView-4 works:
/// 1. Text is encoded by GLM (General Language Model) with bilingual support
/// 2. A SiT (Scalable Interpolant Transformer) processes text and noise tokens
/// 3. Relay diffusion enables efficient high-resolution generation in two stages
/// 4. A 16-channel VAE decodes latents to full images
///
/// Key characteristics:
/// - SiT architecture with scalable interpolant formulation
/// - GLM text encoder for bilingual Chinese-English understanding
/// - Relay diffusion: low-res generation → high-res refinement
/// - 16 latent channels
/// - Strong understanding of Asian cultural contexts
/// - 30 inference steps typical
///
/// Advantages:
/// - Best-in-class bilingual prompt understanding
/// - Strong cultural context for Asian aesthetics
/// - Relay diffusion enables efficient high-res generation
/// - Open-weight model
///
/// Limitations:
/// - Smaller English-only community
/// - Less LoRA/adapter ecosystem
/// - Relay diffusion adds complexity
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: SiT with relay diffusion
/// - Text encoder: GLM (bilingual, 4096-dim)
/// - Hidden size: 2048, 24 layers, 32 heads
/// - Latent channels: 16
/// - Training: Continuous-time diffusion with interpolant formulation
/// - Default: 30 steps, guidance scale 7.5
/// - Resolution: 1024x1024 default
///
/// Reference: Zheng et al., "CogView-4: Bilingual Text-to-Image Generation
/// with Relay Diffusion", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create CogView-4
/// var cogView = new CogView4Model&lt;float&gt;();
///
/// // Generate with Chinese prompt
/// var image = cogView.GenerateFromText(
///     prompt: "A traditional Chinese ink painting of mountains in mist",
///     width: 1024,
///     height: 1024,
///     numInferenceSteps: 30,
///     guidanceScale: 7.5,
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
[ResearchPaper("CogView3: Finer and Faster Text-to-Image Generation via Relay Diffusion", "https://arxiv.org/abs/2403.05121", Year = 2024, Authors = "Zheng et al.")]
public partial class CogView4Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>
    /// Default image width for CogView-4 (1024x1024).
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for CogView-4 (1024x1024).
    /// </summary>
    public const int DefaultHeight = 1024;

    private const int COGVIEW_LATENT_CHANNELS = 16;
    private const int COGVIEW_HIDDEN_SIZE = 2048;
    private const int COGVIEW_NUM_LAYERS = 24;
    private const int COGVIEW_NUM_HEADS = 32;
    private const int COGVIEW_CONTEXT_DIM = 4096;
    private const double COGVIEW_DEFAULT_GUIDANCE = 7.5;
    private const int COGVIEW_DEFAULT_STEPS = 50;

    #endregion

    #region Fields

    private SiTPredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>Our choice: the model samples with guidance, and no published rate was found.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.1;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => COGVIEW_LATENT_CHANNELS;

    /// <inheritdoc />

    /// <summary>
    /// Gets whether this model supports bilingual Chinese-English prompts.
    /// </summary>
    public bool SupportsBilingual => true;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of CogView4Model.
    /// </summary>
    /// <param name="architecture">Optional neural network architecture.</param>
    /// <param name="options">Configuration options. If null, uses CogView relay diffusion defaults.</param>
    /// <param name="scheduler">Custom noise scheduler.</param>
    /// <param name="predictor">Custom SiT noise predictor.</param>
    /// <param name="vae">Custom 16-channel VAE.</param>
    /// <param name="conditioner">GLM bilingual text encoder conditioning.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public CogView4Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        SiTPredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(),
            // CogView4-6B samples a rectified flow with velocity prediction (FlowMatchEulerDiscreteScheduler).
            // THUDM/CogView4-6B: use_dynamic_shifting with the pipeline's calculate_shift (mu = sqrt(n / 256) * 0.75 + 0.25)
            // and time_shift_type "linear", on the grid linspace(1000, 1, N) / 1000.
            scheduler ?? new FlowMatchingScheduler<T>((options ?? CreateDefaultOptions()).CreateSchedulerConfig(),
                useDynamicShifting: true, baseShift: 0.25, maxShift: 0.75, baseImageSequenceLength: 256,
                maxImageSequenceLength: 4096, dynamicShiftRule: FlowMatchingDynamicShiftRule.SquareRootLinearTimeShift)
            {
                SigmaGrid = FlowMatchingSigmaGrid.OneToOneOverTrainSteps,
            },
            architecture)
    {
        _conditioner = conditioner;

        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(COGVIEW_DEFAULT_GUIDANCE);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(
        SiTPredictor<T>? predictor,
        StandardVAE<T>? vae,
        int? seed)
    {
        // CogView4 (Zhipu 2024) uses an SDXL-style 16-channel VAE (cf. paper
        // §3.2 / model card: the bilingual T2I pipeline runs the DiT/SiT-style
        // backbone on 16-channel latents). Predictor input slot must match.
        _predictor = predictor ?? new SiTPredictor<T>(
            inputChannels: COGVIEW_LATENT_CHANNELS,
            seed: seed,
            hiddenSize: PredictorSize.HiddenSize ?? 1152,
            numLayers: PredictorSize.NumLayers ?? 28,
            numHeads: PredictorSize.NumHeads ?? 16);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: COGVIEW_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);
    }

    #endregion

    #region Generation Methods

    // diffusers' CogView4Pipeline default.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => COGVIEW_DEFAULT_STEPS;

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
        var effectiveGuidanceScale = guidanceScale ?? COGVIEW_DEFAULT_GUIDANCE;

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
        var effectiveGuidanceScale = guidanceScale ?? COGVIEW_DEFAULT_GUIDANCE;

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
            Name = "CogView-4",
            Version = "4.0",
            Description = "Bilingual Chinese-English T2I with SiT architecture and relay diffusion",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "sit-relay-diffusion");
        metadata.SetProperty("base_model", "CogView-4");
        metadata.SetProperty("text_encoder", "GLM (bilingual)");
        metadata.SetProperty("context_dim", COGVIEW_CONTEXT_DIM);
        metadata.SetProperty("hidden_size", COGVIEW_HIDDEN_SIZE);
        metadata.SetProperty("num_layers", COGVIEW_NUM_LAYERS);
        metadata.SetProperty("num_heads", COGVIEW_NUM_HEADS);
        metadata.SetProperty("latent_channels", COGVIEW_LATENT_CHANNELS);
        metadata.SetProperty("bilingual", true);
        metadata.SetProperty("default_resolution", DefaultWidth);
        metadata.SetProperty("default_guidance_scale", COGVIEW_DEFAULT_GUIDANCE);
        metadata.SetProperty("default_inference_steps", COGVIEW_DEFAULT_STEPS);

        return metadata;
    }

    #endregion

    /// <inheritdoc />
    /// <remarks>CogView4's transformer reads 2 x 2 latent patches as one token (image_seq_len = h * w / 4).</remarks>
    private protected override int LatentPatchSize => 2;

    /// <summary>
    /// CogView4's noise process (THUDM/CogView4-6B): a rectified flow over 1000 steps with velocity prediction.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions() => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1000,
            BetaStart = 0.0001,
            BetaEnd = 0.02,
            BetaSchedule = BetaSchedule.Linear,
            PredictionType = DiffusionPredictionType.VPrediction
        };
}
