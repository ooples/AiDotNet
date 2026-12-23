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
/// FlowEdit model for image editing via rectified flow inversion and re-generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FlowEdit performs image editing by first inverting the input image to its noise
/// representation using rectified flow ODE inversion, then re-generating with modified
/// text conditioning. This approach preserves image structure while enabling text-guided edits.
/// </para>
/// <para>
/// <b>For Beginners:</b> FlowEdit works by "un-generating" your image back to noise,
/// then re-generating it with a different text prompt. Because it follows a precise
/// mathematical path (rectified flow), it preserves the original image structure while
/// making the changes you describe.
/// </para>
/// <para>
/// Technical specifications:
/// - Base model: FLUX.1 dev (hybrid MMDiT, 3072 hidden, 19+38 layers)
/// - Editing method: Flow ODE inversion + re-generation
/// - No explicit inversion network needed — uses ODE solver directly
/// - Supports partial inversion for structure preservation control
/// - Text encoders: CLIP ViT-L/14 + T5-XXL (inherited from FLUX)
///
/// Reference: Kulikov et al., "FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models", 2024
/// </para>
/// <para>
/// The latents are scaled as FLUX.1's: this model uses its autoencoder. That is a conclusion; no configuration of its own was read.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 28 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new FlowEditModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var edited = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.ImageEditing)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models", "https://arxiv.org/abs/2412.08629", Year = 2024, Authors = "Kulikov et al.")]
public partial class FlowEditModel<T> : LatentDiffusionModelBase<T>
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

    public FlowEditModel(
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
            Name = "FlowEdit",
            Version = "1.0",
            Description = "Inversion-free text-based editing via rectified flow models",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "flux-flow-inversion-editing");
        m.SetProperty("hidden_size", FLUX_HIDDEN_SIZE);
        m.SetProperty("joint_layers", FLUX_JOINT_LAYERS);
        m.SetProperty("single_layers", FLUX_SINGLE_LAYERS);
        m.SetProperty("num_heads", FLUX_NUM_HEADS);
        m.SetProperty("context_dim", FLUX_CONTEXT_DIM);
        m.SetProperty("text_encoder_1", "CLIP ViT-L/14");
        m.SetProperty("text_encoder_2", "T5-XXL");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("editing_method", "flow-ode-inversion");
        m.SetProperty("training", "rectified-flow");
        return m;
    }
}
