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
/// Phased Consistency Model (PCM) for flexible-step generation with phase-based training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PCM divides the diffusion trajectory into phases and enforces consistency within each
/// phase rather than across the entire trajectory. This phased approach allows the model
/// to maintain high quality across different step configurations (1, 2, 4, 8, 16 steps)
/// without the quality degradation seen in standard consistency models at higher steps.
/// </para>
/// <para>
/// <b>For Beginners:</b> Standard consistency models work great at 1-2 steps but lose
/// quality at higher steps. PCM fixes this by dividing the generation process into phases
/// and handling each phase separately. This means you get good results from 1 to 16 steps,
/// giving you maximum flexibility in the speed/quality tradeoff.
/// </para>
/// <para>
/// Reference: Wang et al., "Phased Consistency Model", NeurIPS 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 4 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new PCMModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Phased Consistency Model", "https://arxiv.org/abs/2405.18407", Year = 2024, Authors = "Wang et al.")]
public partial class PCMModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 4;
    private const double DEFAULT_GUIDANCE = 5.0;

    /// <summary>Multi-step SDXL training learning rate (Wang et al. 2024, Sec. 5.1).</summary>
    private const double PCM_LEARNING_RATE = 5e-6;

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly bool _isXLVariant;

    // One of the published 1, 2, 4, 8 and 16-step versions.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 4;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    /// <remarks>The rate of Stable Diffusion 1.5, which it is distilled from: 10 % in the model card.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.1;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    /// <summary>
    /// Initializes a new Phased Consistency Model.
    /// </summary>
    /// <param name="isXLVariant">Whether to use SDXL architecture (default: true).</param>
    public PCMModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        bool isXLVariant = true,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear,
                // Wang et al. 2024, Sec. 5.1 (Implementation): "For models based on SDXL, we used
                // a learning rate of 5e-6" for the multi-step models this default configures
                // (single-step SDXL uses 1e-6). The base class's default (Adam at 1e-3) diverges
                // on an SDXL-scale UNet: the nightly heavy lane measured the averaged
                // noise-prediction objective going non-finite (NaN) after training (#2087).
                LearningRate = PCM_LEARNING_RATE,
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _conditioner = conditioner;
        _isXLVariant = isXLVariant;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        int contextDim = _isXLVariant ? 2048 : 768;
        int[] channelMults = _isXLVariant ? [1, 2, 4] : [1, 2, 4, 4];
        int[] attnRes = _isXLVariant ? [4, 2] : [4, 2, 1];

        _predictor = predictor ?? new UNetNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: channelMults,
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: attnRes,
            contextDim: contextDim, architecture: Architecture, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: _isXLVariant ? UNetNoisePredictor<T>.SdxlTransformerLayersPerBlock : null,
            addEmbeddingInputDim: _isXLVariant ? UNetNoisePredictor<T>.SdxlAddEmbeddingInputDimFor(PredictorSize.BaseChannels ?? 320) : 0);

        double latentScale = _isXLVariant ? 0.13025 : 0.18215;
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentScaleFactor: latentScale, seed: seed);
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "Phased Consistency Model (PCM)",
            Version = "1.0",
            Description = "Phase-based consistency training for flexible 1-16 step generation without quality degradation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "phased-consistency-unet");
        m.SetProperty("base_model", _isXLVariant ? "Stable Diffusion XL" : "Stable Diffusion 1.5");
        m.SetProperty("text_encoder", _isXLVariant ? "CLIP ViT-L/14 + OpenCLIP ViT-bigG/14" : "CLIP ViT-L/14");
        m.SetProperty("context_dim", _isXLVariant ? 2048 : 768);
        m.SetProperty("distillation_method", "phased-consistency");
        m.SetProperty("optimal_steps", 4);
        m.SetProperty("max_recommended_steps", 16);
        m.SetProperty("is_xl_variant", _isXLVariant);
        m.SetProperty("guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        return m;
    }
}
