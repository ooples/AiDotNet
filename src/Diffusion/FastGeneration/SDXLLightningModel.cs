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
/// SDXL Lightning model for 2-8 step high-quality generation via progressive distillation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SDXL Lightning combines progressive distillation with adversarial training for high-quality
/// few-step generation. Available as both full UNet checkpoints and LoRA adapters. Achieves
/// superior quality to SDXL Turbo at 2-4 steps while maintaining SDXL-level aesthetics.
/// </para>
/// <para>
/// <b>For Beginners:</b> SDXL Lightning is ByteDance's answer to SDXL Turbo. It generates
/// beautiful 1024x1024 images in 2-8 steps (vs SDXL's 25-50). Unlike Turbo which works
/// best at 1 step, Lightning excels at 2-4 steps with slightly higher quality. It also
/// comes as a LoRA, so you can apply it to existing SDXL fine-tunes.
/// </para>
/// <para>
/// Reference: Lin et al., "SDXL-Lightning: Progressive Adversarial Diffusion Distillation", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 4 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new SDXLLightningModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SDXL-Lightning: Progressive Adversarial Diffusion Distillation", "https://arxiv.org/abs/2402.13929", Year = 2024, Authors = "Lin et al.")]
public partial class SDXLLightningModel<T> : LatentDiffusionModelBase<T>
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
    private const int SDXL_CONTEXT_DIM = 2048;
    private const double DEFAULT_GUIDANCE = 0.0;
    private const int DEFAULT_STEPS = 4;

    /// <summary>Adam learning rate of the MSE distillation stage (Lin et al. 2024, Sec. 4).</summary>
    private const double SDXL_LIGHTNING_LEARNING_RATE = 1e-5;

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    // num_inference_steps of the published model card.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => DEFAULT_STEPS;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    /// <remarks>Samples without guidance: the ByteDance/SDXL-Lightning model card sets it to 0.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.0;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    /// <summary>
    /// Initializes a new SDXL Lightning model.
    /// </summary>
    public SDXLLightningModel(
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
                BetaSchedule = BetaSchedule.ScaledLinear,
                DefaultInferenceSteps = DEFAULT_STEPS,
                // Lin et al. 2024, Sec. 4 (Implementation): "For the first 128 -> 32 stage with
                // MSE loss, we use learning rate 1e-5 with Adam beta1 = 0.9, beta2 = 0.999" --
                // the noise-prediction stage this model's Train runs. The base class's default
                // (Adam at 1e-3) diverges on an SDXL-scale UNet: the nightly heavy lane measured
                // the averaged noise-prediction objective going non-finite (NaN) after training
                // on runs 38117342722 and 37736539236 (#2087).
                LearningRate = SDXL_LIGHTNING_LEARNING_RATE,
            },
            scheduler ?? new EulerDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: [1, 2, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: [4, 2],
            contextDim: 2048, architecture: Architecture, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: UNetNoisePredictor<T>.SdxlTransformerLayersPerBlock,
            addEmbeddingInputDim: UNetNoisePredictor<T>.SdxlAddEmbeddingInputDimFor(PredictorSize.BaseChannels ?? 320));

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentScaleFactor: 0.13025, seed: seed);
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "SDXL Lightning",
            Version = "1.0",
            Description = "Progressive adversarial distillation for 2-8 step SDXL-quality generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "sdxl-progressive-distilled");
        m.SetProperty("base_model", "Stable Diffusion XL");
        m.SetProperty("text_encoder", "CLIP ViT-L/14 + OpenCLIP ViT-bigG/14");
        m.SetProperty("context_dim", SDXL_CONTEXT_DIM);
        m.SetProperty("distillation_method", "progressive-adversarial");
        m.SetProperty("optimal_steps", DEFAULT_STEPS);
        m.SetProperty("max_recommended_steps", 8);
        m.SetProperty("default_resolution", 1024);
        m.SetProperty("lora_available", true);
        m.SetProperty("guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        return m;
    }
}
