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
/// Easy Consistency Tuning (ECT) model for simple, stable consistency model training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ECT simplifies consistency model training by using a progressive training curriculum
/// that gradually increases the difficulty of the consistency mapping. This removes the
/// need for careful hyperparameter tuning and produces stable training from any pretrained
/// diffusion model.
/// </para>
/// <para>
/// <b>For Beginners:</b> Training consistency models from scratch is tricky — small
/// mistakes in hyperparameters cause training to diverge. ECT makes it easy by starting
/// with small noise differences (easy mappings) and gradually increasing difficulty.
/// Think of it like learning to long-jump: you start with short distances and work up.
/// </para>
/// <para>
/// Reference: Geng et al., "Consistency Models Made Easy", NeurIPS 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 2 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new EasyConsistencyModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Consistency Models Made Easy", "https://arxiv.org/abs/2406.14548", Year = 2024, Authors = "Geng et al.")]
public partial class EasyConsistencyModel<T> : LatentDiffusionModelBase<T>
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

    private const int ECT_LATENT_CHANNELS = 4;
    private const double ECT_DEFAULT_GUIDANCE = 0.0;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    // The paper's two-step sampling.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 2;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    /// <remarks>Samples without guidance: one or two evaluations of the conditional model (Geng et al. 2024, arXiv 2406.14548, whose experiments name no guidance scale).</remarks>
    private protected override double DefaultUnconditionalProbability => 0.0;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => ECT_LATENT_CHANNELS;

    /// <inheritdoc />

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new Easy Consistency Tuning model.
    /// </summary>
    public EasyConsistencyModel(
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
        SetGuidanceScale(ECT_DEFAULT_GUIDANCE);
    }

    #endregion

    #region Initialization

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            inputChannels: ECT_LATENT_CHANNELS,
            outputChannels: ECT_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2, 1],
            contextDim: 768,
            architecture: Architecture,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: ECT_LATENT_CHANNELS,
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
            Name = "Easy Consistency Tuning (ECT)",
            Version = "1.0",
            Description = "Progressive curriculum consistency training for stable single/few-step generation from pretrained diffusion models",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "consistency-model-unet");
        m.SetProperty("base_model", "Stable Diffusion 1.5");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("context_dim", 768);
        m.SetProperty("training_method", "progressive-curriculum");
        m.SetProperty("optimal_steps", PublishedInferenceSteps);
        m.SetProperty("max_recommended_steps", 4);
        m.SetProperty("guidance_scale", ECT_DEFAULT_GUIDANCE);
        m.SetProperty("latent_channels", ECT_LATENT_CHANNELS);
        return m;
    }

    #endregion
}
