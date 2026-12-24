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
/// SD3 Turbo for few-step generation from Stable Diffusion 3 via distillation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Distills the SD3 MMDiT architecture into a 4-8 step generator while preserving the
/// benefits of the triple text encoder (CLIP L, CLIP G, T5-XXL) conditioning. Uses
/// flow-matching-aware distillation adapted for the rectified flow formulation.
/// </para>
/// <para>
/// <b>For Beginners:</b> SD3 uses a powerful new architecture (MMDiT) that produces
/// excellent text rendering and composition. SD3 Turbo makes it 5-10x faster by
/// distilling it to just 4-8 steps while keeping the same high quality.
/// </para>
/// <para>
/// The latents are scaled as Stable Diffusion 3's: this model uses its autoencoder. That is a conclusion; no configuration of its own was read.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 4 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new SD3TurboModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", "https://arxiv.org/abs/2403.03206", Year = 2024, Authors = "Esser et al.")]
public partial class SD3TurboModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 16;
    private const int SD3_CONTEXT_DIM = 4096;
    private const double DEFAULT_GUIDANCE = 0.0;
    private const int DEFAULT_STEPS = 4;

    private MMDiTXNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    // The four steps of the published SD3-Turbo.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => DEFAULT_STEPS;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    public SD3TurboModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        MMDiTXNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
            },
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(MMDiTXNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new MMDiTXNoisePredictor<T>(
            variant: MMDiTXVariant.Medium,
            inputChannels: LATENT_CHANNELS,
            patchSize: 2,
            contextDim: 4096,
            seed: seed,
            hiddenSizeOverride: PredictorSize.HiddenSize ?? 0,
            numLayersOverride: PredictorSize.NumLayers ?? 0,
            numHeadsOverride: PredictorSize.NumHeads ?? 0);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentNormalization: PublishedLatentNormalizations.StableDiffusion3, seed: seed)
        {
            FormerLatentScale = 1.5305
        };
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "SD3 Turbo",
            Version = "1.0",
            Description = "Distilled Stable Diffusion 3 MMDiT for 4-8 step generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "distilled-mmdit");
        m.SetProperty("base_model", "Stable Diffusion 3");
        m.SetProperty("text_encoder", "CLIP-L + CLIP-G + T5-XXL");
        m.SetProperty("context_dim", SD3_CONTEXT_DIM);
        m.SetProperty("distillation_method", "flow-matching-aware-distillation");
        m.SetProperty("optimal_steps", DEFAULT_STEPS);
        m.SetProperty("max_recommended_steps", 8);
        m.SetProperty("guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        return m;
    }
}
