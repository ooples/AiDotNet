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

namespace AiDotNet.Diffusion.MotionGeneration;

/// <summary>
/// MotionDiffuse model for fine-grained text-driven motion generation with body part control.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MotionDiffuse provides fine-grained control over body part motions through separate
/// text conditioning for different body segments (arms, legs, torso). It uses a
/// part-aware cross-attention mechanism to bind text descriptions to specific body parts.
/// </para>
/// <para>
/// <b>For Beginners:</b> MotionDiffuse gives you more control over body animation than
/// MDM. You can describe what each body part should do separately — like "wave the right
/// hand while walking forward" — and each part follows its own instruction precisely.
/// </para>
/// <para>
/// Reference: Zhang et al., "MotionDiffuse: Text-Driven Human Motion Generation with Diffusion Model", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 263, DefaultInferenceSteps = 50 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 263, 196 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MotionDiffuseModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var motion = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.MotionGeneration)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MotionDiffuse: Text-Driven Human Motion Generation with Diffusion Model", "https://arxiv.org/abs/2208.15001", Year = 2024, Authors = "Zhang et al.")]
public partial class MotionDiffuseModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    /// <summary>
    /// Number of motion feature dimensions per frame (263 = 3 root velocity + 6*N joint rotations + ...).
    /// This is the motion representation size, not the VAE latent channel count.
    /// </summary>
    private const int MOTION_FEATURE_DIM = 263;
    private const int VAE_LATENT_CHANNELS = 4;
    private const double DEFAULT_GUIDANCE = 2.5;

    private SiTPredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => VAE_LATENT_CHANNELS;

    public MotionDiffuseModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, SiTPredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new DiffusionModelOptions<T> { TrainTimesteps = 1000, BetaStart = 0.0001, BetaEnd = 0.02, BetaSchedule = BetaSchedule.Linear },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()), architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(SiTPredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        // MotionDiffuse (Zhang et al. 2022) §3.2: cross-modal transformer
        // diffuses on motion latents. The standard motion-VAE produces
        // VAE_LATENT_CHANNELS-dim latents — the predictor's input-channel
        // slot must match.
        _predictor = predictor ?? new SiTPredictor<T>(
            inputChannels: VAE_LATENT_CHANNELS,
            seed: seed,
            hiddenSize: PredictorSize.HiddenSize ?? 1152,
            numLayers: PredictorSize.NumLayers ?? 28,
            numHeads: PredictorSize.NumHeads ?? 16);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: VAE_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "MotionDiffuse",
            Version = "1.0",
            Description = "Fine-grained body part text-driven motion generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "part-aware-motion-diffusion");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("motion_dimensions", MOTION_FEATURE_DIM);
        m.SetProperty("guidance_scale", DEFAULT_GUIDANCE);
        return m;
    }
}
