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
/// Multi-Step Consistency Model that bridges single-step and multi-step generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Extends consistency models to support configurable multi-step generation with improved
/// quality. While standard consistency models map noisy→clean in one step, this variant
/// chains multiple consistency steps with intermediate noise injection for better quality
/// at the cost of slightly more compute.
/// </para>
/// <para>
/// <b>For Beginners:</b> Single-step generation is fast but can lack detail. This model
/// lets you trade speed for quality: use 1 step for real-time previews, 2-4 steps for
/// high-quality results. Each additional step refines the image, similar to how an artist
/// might do a rough sketch first, then add details in subsequent passes.
/// </para>
/// <para>
/// Reference: Based on Consistency Models (Song et al., 2023) with multi-step extensions
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 3 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MultiStepConsistencyModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Multistep Consistency Models", "https://arxiv.org/abs/2403.06807", Year = 2024, Authors = "Heek et al.")]
public partial class MultiStepConsistencyModel<T> : LatentDiffusionModelBase<T>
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

    private const int MSCM_LATENT_CHANNELS = 4;
    private const double MSCM_DEFAULT_GUIDANCE = 0.0;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    // Two-step sampling (Song et al. 2023, algorithm 1).
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 2;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>Samples without guidance: Heek et al. 2024 (arXiv 2403.06807) used it on the base ImageNet128 experiments only.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.0;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => MSCM_LATENT_CHANNELS;

    /// <inheritdoc />

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new Multi-Step Consistency Model.
    /// </summary>
    public MultiStepConsistencyModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(MSCM_DEFAULT_GUIDANCE);
    }

    #endregion

    #region Initialization

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            inputChannels: MSCM_LATENT_CHANNELS,
            outputChannels: MSCM_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2, 1],
            contextDim: 768,
            architecture: Architecture,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: MSCM_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentScaleFactor: 0.18215, seed: seed);
    }

    #endregion

    #region Parameters



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "Multi-Step Consistency Model",
            Version = "1.0",
            Description = "Configurable multi-step consistency model bridging single-step speed and multi-step quality",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "multi-step-consistency-unet");
        m.SetProperty("base_model", "Stable Diffusion 1.5");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("context_dim", 768);
        m.SetProperty("optimal_steps", 2);
        m.SetProperty("max_recommended_steps", 8);
        m.SetProperty("guidance_scale", MSCM_DEFAULT_GUIDANCE);
        m.SetProperty("latent_channels", MSCM_LATENT_CHANNELS);
        return m;
    }

    #endregion
}
