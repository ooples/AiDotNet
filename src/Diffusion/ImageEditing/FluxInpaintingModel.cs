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
/// FLUX Fill model for mask-guided inpainting using rectified flow transformers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Uses a FLUX-style transformer with 19 double-stream and 38 single-stream blocks on 16-channel latents.
/// </para>
/// <para>
/// <b>Limitation:</b> the published FLUX.1 Fill transformer also reads the masked image and the mask. This one reads only the
/// noisy latent and inpaints as diffusers' FluxInpaintPipeline does with plain FLUX.1: the original is put back outside the
/// mask after every step.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is inpainting built on the FLUX architecture, which is
/// known for excellent image quality. It fills in masked regions using FLUX's advanced
/// transformer-based generation, producing results with 16-channel latent precision
/// and superior text understanding from dual encoders.
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: FLUX hybrid MMDiT (19 joint + 38 single blocks)
/// - Hidden size: 3072, 24 attention heads
/// - Text encoders: CLIP ViT-L/14 (768-dim) + T5-XXL (4096-dim)
/// - Latent space: 16 channels, patch size 2
/// - Training: Rectified flow matching
/// - Resolution: Up to 2048x2048 (aspect-ratio aware)
///
/// Reference: Black Forest Labs, "FLUX.1 Fill", 2024
/// </para>
/// <para>
/// The latents are scaled as FLUX.1's: this model uses its autoencoder. That is a conclusion; no configuration of its own was read.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 28 };
/// var maskedInput = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new FluxInpaintingModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var inpainted = result.Predict(maskedInput);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Inpainting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FLUX.1 Fill", "https://blackforestlabs.ai/flux-1-tools/", Year = 2024, Authors = "Black Forest Labs")]
public partial class FluxInpaintingModel<T> : LatentDiffusionModelBase<T>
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
    private const int FLUX_HIDDEN_SIZE = 3072;
    private const int FLUX_JOINT_LAYERS = 19;
    private const int FLUX_SINGLE_LAYERS = 38;
    private const int FLUX_NUM_HEADS = 24;
    private const int FLUX_CONTEXT_DIM = 4096;
    private const double DEFAULT_GUIDANCE = 3.5;
    private const int DEFAULT_STEPS = 50;

    private FluxDoubleStreamPredictor<T> _predictor;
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
    /// <inheritdoc />

    public FluxInpaintingModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, FluxDoubleStreamPredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new DiffusionModelOptions<T> { TrainTimesteps = 1000, BetaStart = 0.0001, BetaEnd = 1.0, BetaSchedule = BetaSchedule.Linear },
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()), architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(FluxDoubleStreamPredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new FluxDoubleStreamPredictor<T>(
            inputChannels: 16,
            hiddenSize: PredictorSize.HiddenSize ?? FluxDoubleStreamPredictor<T>.PaperHiddenSize,
            numJointLayers: PredictorSize.NumLayers ?? FluxDoubleStreamPredictor<T>.PaperNumJointLayers,
            numSingleLayers: PredictorSize.NumSingleLayers ?? FluxDoubleStreamPredictor<T>.PaperNumSingleLayers,
            numHeads: PredictorSize.NumHeads ?? FluxDoubleStreamPredictor<T>.PaperNumHeads,
            seed: seed);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4], numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentNormalization: PublishedLatentNormalizations.Flux1, seed: seed)
        {
            FormerLatentScale = 1.5305
        };
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "FLUX Fill",
            Version = "1.0",
            Description = "FLUX rectified flow transformer for high-quality mask-guided inpainting",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "flux-double-stream-inpainting");
        m.SetProperty("hidden_size", FLUX_HIDDEN_SIZE);
        m.SetProperty("joint_layers", FLUX_JOINT_LAYERS);
        m.SetProperty("single_layers", FLUX_SINGLE_LAYERS);
        m.SetProperty("num_heads", FLUX_NUM_HEADS);
        m.SetProperty("context_dim", FLUX_CONTEXT_DIM);
        m.SetProperty("text_encoder_1", "CLIP ViT-L/14");
        m.SetProperty("text_encoder_2", "T5-XXL");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("default_steps", DEFAULT_STEPS);
        m.SetProperty("training", "rectified-flow");
        return m;
    }
}
