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

namespace AiDotNet.Diffusion.FastGeneration;

/// <summary>
/// Latent Consistency Model (LCM) for fast few-step image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Latent Consistency Models (LCM) distill pre-trained latent diffusion models into
/// fast inference models that can generate high-quality images in 2-8 steps.
/// LCM uses consistency distillation in latent space to learn a one-step mapping.
/// </para>
/// <para>
/// <b>For Beginners:</b> LCM makes Stable Diffusion much faster:
///
/// How LCM works:
/// 1. Starts with a pre-trained SD model (1.5, 2.1, or SDXL)
/// 2. Uses consistency distillation to learn a shortcut through the denoising process
/// 3. The distilled model can skip most denoising steps (2-8 instead of 20-50)
/// 4. LCM-LoRA allows applying this speedup to ANY fine-tuned model
///
/// Key characteristics:
/// - 2-8 step generation (vs 20-50 for standard SD)
/// - Based on consistency distillation (not adversarial training)
/// - Reads the guidance scale as an input, so guidance costs no second prediction
/// - LCM-LoRA variant: lightweight adapter compatible with any SD fine-tune
/// - Compatible with SD 1.5, SD 2.1, and SDXL base models
///
/// Advantages:
/// - 5-10x faster than standard SD
/// - LCM-LoRA is composable with other LoRAs
/// - Maintains good quality at 4 steps
/// - Open-source and widely available
///
/// Limitations:
/// - Slightly lower diversity than full-step models
/// - Very low step counts (1-2) may show artifacts
/// - No negative prompts, because there is no unconditional prediction to steer away from
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Consistency-distilled latent diffusion model
/// - Base: SD 1.5/2.1/SDXL U-Net with consistency training
/// - Distillation: Latent Consistency Distillation (LCD)
/// - Optimal steps: 4 (good quality/speed tradeoff)
/// - Guidance scale: 8.5 by default, embedded in 256 values and added to the timestep
/// - Scheduler: LCM scheduler with skipping timesteps and fresh noise after every step but the last
/// - LCM-LoRA: ~67M adapter parameters for any SD fine-tune
///
/// Reference: Luo et al., "Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create LCM for fast generation
/// var lcm = new LatentConsistencyModel&lt;float&gt;();
///
/// // Generate in just 4 steps
/// var image = lcm.GenerateFromText(
///     prompt: "A beautiful landscape painting",
///     width: 512,
///     height: 512,
///     numInferenceSteps: 4,
///     guidanceScale: 8.5,
///     seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference", "https://arxiv.org/abs/2310.04378", Year = 2023, Authors = "Luo et al.")]
public partial class LatentConsistencyModel<T> : LatentDiffusionModelBase<T>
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
    /// Default image width for LCM (matches SD 1.5).
    /// </summary>
    public const int DefaultWidth = 512;

    /// <summary>
    /// Default image height for LCM (matches SD 1.5).
    /// </summary>
    public const int DefaultHeight = 512;

    private const int LCM_LATENT_CHANNELS = 4;

    /// <summary>
    /// Cross-attention dimension (768 for SD 1.5 base, 1024 for SD 2.1 base).
    /// </summary>
    private const int LCM_CROSS_ATTENTION_DIM = 768;

    /// <summary>The guidance scale of diffusers' LatentConsistencyModelPipeline, on Stable Diffusion's scale (1 = none).</summary>
    private const double LCM_DEFAULT_GUIDANCE_SCALE = 8.5;

    /// <summary>
    /// The default for a U-Net of the caller's without a guidance input, which guides with two predictions: a distilled
    /// network needs far less of that.
    /// </summary>
    private const double TWO_PREDICTION_GUIDANCE_SCALE = 1.5;

    /// <summary>The published U-Net's <c>time_cond_proj_dim</c> (SimianLuo/LCM_Dreamshaper_v7).</summary>
    private const int LCM_GUIDANCE_EMBEDDING_DIM = 256;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly string _baseModel;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>Takes the guidance scale as an input instead of an unconditional prediction: Luo et al. 2023 (arXiv 2310.04378), one-stage guided distillation.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.0;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => LCM_LATENT_CHANNELS;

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
    /// Gets the base model identifier ("SD1.5", "SD2.1", or "SDXL").
    /// </summary>
    public string BaseModel => _baseModel;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of LatentConsistencyModel with full customization support.
    /// </summary>
    /// <param name="options">
    /// Configuration options. If null, uses LCM defaults.
    /// </param>
    /// <param name="scheduler">
    /// Custom noise scheduler. If null, creates the LCM scheduler with the published settings.
    /// </param>
    /// <param name="unet">
    /// Custom U-Net. If null, creates the SD 1.5 U-Net with a guidance-scale input. A U-Net without that input
    /// (<c>timeConditionDim</c> 0) is guided with two predictions per step, at a default scale of 1.5.
    /// </param>
    /// <param name="vae">
    /// Custom VAE. If null, creates the standard SD VAE.
    /// </param>
    /// <param name="conditioner">
    /// Text encoder conditioning module.
    /// </param>
    /// <param name="baseModel">
    /// Base model identifier: "SD1.5", "SD2.1", or "SDXL" (default: "SD1.5").
    /// </param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public LatentConsistencyModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        string baseModel = "SD1.5",
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new LCMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _conditioner = conditioner;
        _baseModel = baseModel;

        InitializeLayers(unet, vae, seed);

        SetGuidanceScale(_unet.SupportsCFG ? TWO_PREDICTION_GUIDANCE_SCALE : LCM_DEFAULT_GUIDANCE_SCALE);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the consistency-distilled U-Net and VAE layers,
    /// using custom layers from the user if provided or creating industry-standard
    /// layers from the LCM paper.
    /// </summary>
    [MemberNotNull(nameof(_unet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        StandardVAE<T>? vae,
        int? seed)
    {
        var contextDim = _baseModel switch
        {
            "SDXL" => 2048,
            "SD2.1" => 1024,
            _ => LCM_CROSS_ATTENTION_DIM
        };

        // Consistency-distilled U-Net (same architecture as base, distilled weights)
        _unet = unet ?? new UNetNoisePredictor<T>(
            inputChannels: LCM_LATENT_CHANNELS,
            outputChannels: LCM_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2, 1],
            contextDim: contextDim,
            architecture: Architecture,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            timeConditionDim: LCM_GUIDANCE_EMBEDDING_DIM);

        // Standard SD VAE
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LCM_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.18215,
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
        int numInferenceSteps = 4,
        double? guidanceScale = null,
        int? seed = null)
    {
        RefuseNegativePrompt(negativePrompt);
        return base.GenerateFromText(
            prompt,
            negativePrompt,
            width,
            height,
            numInferenceSteps,
            guidanceScale,
            seed);
    }

    /// <inheritdoc />
    public override Tensor<T> ImageToImage(
        Tensor<T> inputImage,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.5,
        int numInferenceSteps = 4,
        double? guidanceScale = null,
        int? seed = null)
    {
        RefuseNegativePrompt(negativePrompt);
        return base.ImageToImage(
            inputImage,
            prompt,
            negativePrompt,
            strength,
            numInferenceSteps,
            guidanceScale,
            seed);
    }

    /// <inheritdoc />
    public override Tensor<T> Inpaint(
        Tensor<T> inputImage,
        Tensor<T> mask,
        string prompt,
        string? negativePrompt = null,
        int numInferenceSteps = 4,
        double? guidanceScale = null,
        int? seed = null)
    {
        RefuseNegativePrompt(negativePrompt);
        return base.Inpaint(inputImage, mask, prompt, negativePrompt, numInferenceSteps, guidanceScale, seed);
    }

    private void RefuseNegativePrompt(string? negativePrompt)
    {
        if (!_unet.SupportsCFG && !string.IsNullOrEmpty(negativePrompt))
            throw new ArgumentException(
                "A latent consistency model makes one guided prediction per step and has no unconditional one for a negative "
                + "prompt to replace. Leave the negative prompt out.", nameof(negativePrompt));
    }

    /// <inheritdoc />
    /// <remarks>The LCM scheduler adds fresh noise after every step but the last, as in diffusers.</remarks>
    private protected override Vector<T> TakeSchedulerStep(
        Vector<T> prediction, int timestep, Vector<T> sample, int[] latentShape, Random rng)
    {
        var timesteps = Scheduler.Timesteps;
        if (Scheduler is not LCMScheduler<T> || timestep == timesteps[timesteps.Length - 1])
            return base.TakeSchedulerStep(prediction, timestep, sample, latentShape, rng);
        return Scheduler.Step(prediction, timestep, sample, NumOps.One, SampleNoiseTensor(latentShape, rng).ToVector());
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
            Name = "Latent Consistency Model",
            Version = "1.0",
            Description = $"Latent Consistency Model distilled from {_baseModel} for fast 2-8 step generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "consistency-distilled-latent-diffusion");
        metadata.SetProperty("base_model", _baseModel);
        metadata.SetProperty("optimal_steps", 4);
        metadata.SetProperty("guidance_scale", GuidanceScale);
        metadata.SetProperty("latent_channels", LCM_LATENT_CHANNELS);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion
}
