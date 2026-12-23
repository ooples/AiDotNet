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
/// Lumina Image 2.0 model for high-resolution text-to-image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Lumina Image 2.0 uses a Flag-DiT (Flow-Aware Generative DiT) architecture with improved
/// multi-resolution support and efficient attention mechanisms. It features Gemma text encoding
/// and flow matching training for generating images up to 2K resolution with excellent detail.
/// </para>
/// <para>
/// <b>For Beginners:</b> Lumina Image 2.0 is an open-source model from the Lumina framework.
///
/// How Lumina Image 2.0 works:
/// 1. Text is encoded by Gemma 2B for strong multilingual understanding
/// 2. A Flag-DiT (Flow-Aware Generative DiT) processes tokens with flow matching
/// 3. Multi-resolution support handles different aspect ratios natively
/// 4. A 16-channel VAE decodes latents to high-resolution images
///
/// Key characteristics:
/// - Flag-DiT architecture with flow-aware generation
/// - Gemma 2B text encoder
/// - Native multi-resolution and aspect ratio support
/// - 2B parameters in the transformer
/// - 16 latent channels
/// - Up to 2K resolution generation
///
/// Advantages:
/// - Open-source with permissive license
/// - Native multi-resolution support
/// - Good quality-to-compute ratio
/// - Flexible aspect ratio handling
/// </para>
/// <para>
/// Reference: Gao et al., "Lumina-Image: High-Resolution Image Generation with
/// Flow-Aware Generative Transformers", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 28 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new LuminaImage2Model&lt;float&gt;(options: options))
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
[ResearchPaper("Lumina-Image 2.0: A Unified and Efficient Image Generative Framework", "https://arxiv.org/abs/2503.21758", Year = 2025, Authors = "Gao et al.")]
public partial class LuminaImage2Model<T> : LatentDiffusionModelBase<T>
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

    public const int DefaultWidth = 1024;
    public const int DefaultHeight = 1024;

    private const int LUMINA_LATENT_CHANNELS = 16;
    private const int LUMINA_HIDDEN_SIZE = 2048;
    private const int LUMINA_NUM_LAYERS = 32;
    private const int LUMINA_CONTEXT_DIM = 2048;
    private const double LUMINA_DEFAULT_GUIDANCE = 4.0;
    private const int LUMINA_DEFAULT_STEPS = 30;

    #endregion

    #region Fields

    private FlagDiTPredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    /// <remarks>Alpha-VLLM/Lumina-Image-2.0, finetune.py: caption_dropout_prob = 0.1.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.1;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LUMINA_LATENT_CHANNELS;
    /// <inheritdoc />

    #endregion

    #region Constructor

    public LuminaImage2Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        FlagDiTPredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000, BetaStart = 0.0001, BetaEnd = 1.0, BetaSchedule = BetaSchedule.Linear
            },
            // Rectified-flow Euler sampling as the reference pipeline: shift 6.0 (Lumina-Image-2.0 scheduler config).
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow(), shift: 6.0),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(LUMINA_DEFAULT_GUIDANCE);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(FlagDiTPredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        // Lumina-Image 2.0's model.py leaves the caption projection random; its other zero starts are Lumina-T2X's.
        _predictor = predictor ?? new FlagDiTPredictor<T>(
            seed: seed,
            hiddenSize: PredictorSize.HiddenSize ?? 4096,
            numLayers: PredictorSize.NumLayers ?? 32,
            numHeads: PredictorSize.NumHeads ?? 32,
            numKVHeads: PredictorSize.NumKeyValueHeads ?? 8).WithRandomCaptionProjection();
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LUMINA_LATENT_CHANNELS, baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4], numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, seed: seed);
    }

    #endregion

    #region Generation Methods

    // diffusers' Lumina2Pipeline default.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => LUMINA_DEFAULT_STEPS;

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt, string? negativePrompt = null,
        int width = DefaultWidth, int height = DefaultHeight,
        int? numInferenceSteps = null,
        double? guidanceScale = null, int? seed = null)
    {
        return base.GenerateFromText(prompt, negativePrompt, width, height,
            numInferenceSteps, guidanceScale ?? LUMINA_DEFAULT_GUIDANCE, seed);
    }

    /// <inheritdoc />
    public override Tensor<T> ImageToImage(
        Tensor<T> inputImage, string prompt, string? negativePrompt = null,
        double strength = 0.75, int? numInferenceSteps = null,
        double? guidanceScale = null, int? seed = null)
    {
        return base.ImageToImage(inputImage, prompt, negativePrompt, strength,
            numInferenceSteps, guidanceScale ?? LUMINA_DEFAULT_GUIDANCE, seed);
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
        var m = new ModelMetadata<T>
        {
            Name = "Lumina Image 2.0", Version = "2.0",
            Description = "Flag-DiT with flow matching, Gemma text encoder, and multi-resolution support",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount), Complexity = ParameterCount
        };
        m.SetProperty("architecture", "flag-dit-flow-matching");
        m.SetProperty("base_model", "Lumina-Image 2.0");
        m.SetProperty("text_encoder", "Gemma 2B");
        m.SetProperty("context_dim", LUMINA_CONTEXT_DIM);
        m.SetProperty("hidden_size", LUMINA_HIDDEN_SIZE);
        m.SetProperty("num_layers", LUMINA_NUM_LAYERS);
        m.SetProperty("latent_channels", LUMINA_LATENT_CHANNELS);
        m.SetProperty("multi_resolution", true);
        m.SetProperty("default_resolution", DefaultWidth);
        m.SetProperty("max_resolution", 2048);
        m.SetProperty("default_guidance_scale", LUMINA_DEFAULT_GUIDANCE);
        m.SetProperty("default_inference_steps", LUMINA_DEFAULT_STEPS);
        return m;
    }

    #endregion
}
