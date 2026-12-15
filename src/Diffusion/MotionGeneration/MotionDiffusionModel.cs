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
/// Motion Diffusion Model (MDM) for text-to-motion generation of human body movements.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MDM generates human motion sequences from text descriptions using a transformer-based
/// diffusion model. It operates in joint rotation space, producing temporally coherent
/// body animations that match the text description.
/// </para>
/// <para>
/// <b>For Beginners:</b> MDM generates 3D human body animations from text. Describe a
/// motion like "a person doing a jumping jack" and MDM produces the corresponding body
/// movement animation with realistic joint rotations and timing.
/// </para>
/// <para>
/// Reference: Tevet et al., "Human Motion Diffusion Model", ICLR 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 263, DefaultInferenceSteps = 50 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 263, 196 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MotionDiffusionModel&lt;float&gt;(options: options))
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
[ResearchPaper("Human Motion Diffusion Model", "https://arxiv.org/abs/2209.14916", Year = 2023, Authors = "Tevet et al.")]
public partial class MotionDiffusionModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 263;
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
    public override int LatentChannels => LATENT_CHANNELS;

    public MotionDiffusionModel(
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
        // MDM / MotionDiffusionModel (Tevet et al. 2023, "Human Motion
        // Diffusion Model") §3.1: each frame is a 263-dim joint-pose feature
        // (HumanML3D representation). The predictor runs on these directly,
        // no spatial latent — set inputChannels to LATENT_CHANNELS so
        // patchify shapes line up.
        _predictor = predictor ?? new SiTPredictor<T>(
            inputChannels: LATENT_CHANNELS,
            seed: seed,
            hiddenSize: PredictorSize.HiddenSize ?? 1152,
            numLayers: PredictorSize.NumLayers ?? 28,
            numHeads: PredictorSize.NumHeads ?? 16);
        _vae = vae ?? new StandardVAE<T>(inputChannels: LATENT_CHANNELS, latentChannels: LATENT_CHANNELS,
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
            Name = "MDM",
            Version = "1.0",
            Description = "Text-to-motion generation for human body animation sequences",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "transformer-motion-diffusion");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("motion_dimensions", LATENT_CHANNELS);
        m.SetProperty("guidance_scale", DEFAULT_GUIDANCE);
        return m;
    }
}
