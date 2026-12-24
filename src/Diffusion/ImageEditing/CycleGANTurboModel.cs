using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.Diffusion.ImageEditing;

/// <summary>
/// CycleGAN-Turbo model combining CycleGAN unpaired translation with a diffusion backbone.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Combines the unpaired image-to-image translation paradigm of CycleGAN with a
/// pre-trained SD-Turbo backbone (Stable Diffusion 2.1 distilled for one step). Uses cycle consistency loss on a
/// diffusion U-Net to enable single-step unpaired domain translation with high fidelity.
/// </para>
/// <para>
/// <b>For Beginners:</b> CycleGAN-Turbo translates images between two styles (like
/// photos to paintings, summer to winter) using a single fast step. Unlike traditional
/// CycleGAN, it leverages a pre-trained SD-Turbo model for much higher quality results.
/// </para>
/// <para>
/// Technical specifications:
/// - Base model: the stabilityai/sd-turbo U-Net (SD 2.1 layout) with cycle consistency fine-tuning, as the
///   reference implementation (GaParmar/img2img-turbo) loads it; the source image's latent is its input
/// - Text encoder: OpenCLIP ViT-H/14 (1024 context)
/// - Input channels: 4 (the encoded source image)
/// - Inference: Single-step (1 NFE)
/// - Guidance: 1.0 (single-step, no CFG needed)
/// - Training: Cycle consistency + adversarial loss on SD-Turbo
///
/// Reference: Parmar et al., "One-Step Image Translation with Text-to-Image Models", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 1 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new CycleGANTurboModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var translated = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.GAN)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.ImageEditing)]
[ModelTask(ModelTask.StyleTransfer)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("One-Step Image Translation with Text-to-Image Models", "https://arxiv.org/abs/2403.12036", Year = 2024, Authors = "Parmar et al.")]
public partial class CycleGANTurboModel<T> : LatentDiffusionModelBase<T>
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
    private const int CONTEXT_DIM = 1024;
    private const double DEFAULT_GUIDANCE = 1.0;
    private const int DEFAULT_STEPS = 1;

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    // The paper's single step.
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

    public CycleGANTurboModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new DiffusionModelOptions<T> { TrainTimesteps = 1000, BetaStart = 0.00085, BetaEnd = 0.012, BetaSchedule = BetaSchedule.ScaledLinear },
            scheduler ?? new EulerDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()), architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: LATENT_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: [4, 2, 1], contextDim: CONTEXT_DIM, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "CycleGAN-Turbo",
            Version = "1.0",
            Description = "Single-step unpaired image translation with an SD-Turbo backbone and cycle consistency",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "cyclegan-sd-turbo");
        m.SetProperty("base_model", "SD-Turbo (Stable Diffusion 2.1)");
        m.SetProperty("text_encoder", "OpenCLIP ViT-H/14");
        m.SetProperty("context_dim", CONTEXT_DIM);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("default_steps", DEFAULT_STEPS);
        m.SetProperty("training", "cycle-consistency-adversarial");
        return m;
    }
}
