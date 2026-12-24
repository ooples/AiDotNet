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

namespace AiDotNet.Diffusion.Video;

/// <summary>
/// Lumina-T2X model — transformer-based text-to-any generation (image, video, 3D, audio).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Lumina-T2X is a unified transformer framework for generating multiple modalities
/// from text: images, videos, 3D objects, and audio. It uses a Flag-DiT backbone
/// with resolution-aware positional encoding.
/// </para>
/// <para>
/// <b>For Beginners:</b> Lumina-T2X is a unified model for multiple generation tasks:
///
/// Key characteristics:
/// - Single architecture generates images, videos, 3D, and audio
/// - Flag-DiT: improved DiT with flow matching
/// - Resolution-aware encoding: handles any aspect ratio
/// - Gemma text encoder for multilingual prompts
/// - Scalable from 0.6B to 7B parameters
///
/// Use Lumina-T2X when you need:
/// - Multi-modal generation from text
/// - Flexible resolution/aspect ratio support
/// - Research into unified generation
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Flag-DiT with flow matching
/// - Text encoder: Gemma-2B (2048-dim)
/// - Resolution: up to 2048x2048
/// - Latent channels: 4, 8x downsampling
/// - Flow matching with velocity prediction
///
/// Reference: Gao et al., "Lumina-T2X: Transforming Text into Any Modality", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 30 };
///
/// var trainX = Tensor&lt;float&gt;.CreateRandom(2, 4, 32, 32);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(2, 4, 32, 32);
///
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new LuminaT2XModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
///
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 128, 128 });
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Lumina-T2X: Transforming Text into Any Modality, Resolution, and Duration via Flow-based Large Diffusion Transformers", "https://arxiv.org/abs/2405.05945", Year = 2024, Authors = "Gao et al.")]
[DistinctImplementationOf(typeof(AiDotNet.Diffusion.TextToImage.LuminaT2XModel<>), "the paper trains a separate Flag-DiT per modality; this is the video generator, configured for frames and duration")]
public partial class LuminaT2XModel<T> : LatentDiffusionModelBase<T>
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
    private const double DEFAULT_GUIDANCE_SCALE = 4.0;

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

    public LuminaT2XModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? dit = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000, BetaStart = 0.0001,
                BetaEnd = 0.02, BetaSchedule = BetaSchedule.Linear,
                PredictionType = DiffusionPredictionType.VPrediction
            },
            // Alpha-VLLM/Lumina-Next-SFT-diffusers scheduler_config.json: FlowMatchEulerDiscreteScheduler, shift 1.0
            // (rectified flow, velocity), as the text-to-image LuminaT2XModel.
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow(), shift: 1.0),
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
    private void InitializeLayers(DiTNoisePredictor<T>? dit, StandardVAE<T>? vae, int? seed)
    {
        _dit = dit ?? new DiTNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS, hiddenSize: PredictorSize.HiddenSize ?? 1536,
            numLayers: PredictorSize.NumLayers ?? 30, numHeads: PredictorSize.NumHeads ?? 16, patchSize: 2,
            contextDim: CROSS_ATTENTION_DIM, seed: seed)
        {
            ZeroStart = TransformerZeroStart.IdentityBlocksAndZeroOutput | TransformerZeroStart.FinalModulation
        };

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentScaleFactor: 0.13025, seed: seed);
    }

    #endregion

    #region Generation Methods

    // diffusers' LuminaPipeline default.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 30;

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt, string? negativePrompt = null,
        int width = DefaultWidth, int height = DefaultHeight,
        int? numInferenceSteps = null, double? guidanceScale = null, int? seed = null)
    {
        return base.GenerateFromText(prompt, negativePrompt, width, height,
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
        var m = new ModelMetadata<T>
        {
            Name = "Lumina-T2X", Version = "1.0",
            Description = "Lumina-T2X unified text-to-any generation framework",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount), Complexity = ParameterCount
        };
        m.SetProperty("architecture", "flag-dit-flow-matching");
        m.SetProperty("modalities", "image,video,3d,audio");
        m.SetProperty("text_encoder", "Gemma-2B");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_resolution", DefaultWidth);
        return m;
    }

    #endregion
}
