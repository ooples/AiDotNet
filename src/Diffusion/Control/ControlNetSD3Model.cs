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

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// ControlNet adapted for Stable Diffusion 3's MMDiT architecture.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Adapts ControlNet conditioning for SD3's Multi-Modal Diffusion Transformer (MMDiT)
/// architecture. Uses 16-channel latent space and supports dual text encoders
/// (CLIP + T5) for enhanced prompt understanding with control signal injection.
/// </para>
/// <para>
/// <b>For Beginners:</b> This brings ControlNet control to Stable Diffusion 3 models.
/// SD3 uses a completely different architecture from SD1.5/SDXL, so this version
/// is specially designed to inject control signals into the transformer blocks.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlNet for Stable Diffusion 3
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 16,
///     DefaultInferenceSteps = 28
/// };
///
/// // Generate with control on SD3's MMDiT architecture
/// var controlImage = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 1024, 1024 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNetSD3Model&lt;float&gt;(options: options, controlType: ControlType.Canny))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(controlImage);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Adding Conditional Control to Text-to-Image Diffusion Models", "https://arxiv.org/abs/2302.05543")]
public partial class ControlNetSD3Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_controlEncoder);
    }

    private const int SD3_LATENT_CHANNELS = 16;
    private const int SD3_CONTEXT_DIM = 4096;
    private const double DEFAULT_GUIDANCE = 7.0;

    private MMDiTXNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private ControlNetEncoder<T> _controlEncoder;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly ControlType _controlType;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => SD3_LATENT_CHANNELS;
    /// <inheritdoc />

    /// <summary>
    /// Initializes a new ControlNet-SD3 model.
    /// </summary>
    public ControlNetSD3Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        MMDiTXNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        ControlType controlType = ControlType.Canny,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 1.0,
                BetaSchedule = BetaSchedule.Linear
            },
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
            architecture)
    {
        _controlType = controlType;
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae), nameof(_controlEncoder))]
    private void InitializeLayers(MMDiTXNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new MMDiTXNoisePredictor<T>(
            seed: seed,
            hiddenSizeOverride: PredictorSize.HiddenSize ?? 0,
            numLayersOverride: PredictorSize.NumLayers ?? 0,
            numHeadsOverride: PredictorSize.NumHeads ?? 0);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: SD3_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);

        _controlEncoder = new ControlNetEncoder<T>(
            inputChannels: 3,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            seed: seed);
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet-SD3",
            Version = "1.0",
            Description = "ControlNet adapted for Stable Diffusion 3 MMDiT architecture",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "mmdit-x-controlnet");
        metadata.SetProperty("base_model", "Stable Diffusion 3");
        metadata.SetProperty("text_encoder", "CLIP-L + CLIP-G + T5-XXL");
        metadata.SetProperty("context_dim", SD3_CONTEXT_DIM);
        metadata.SetProperty("control_type", _controlType.ToString());
        metadata.SetProperty("latent_channels", SD3_LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", DEFAULT_GUIDANCE);

        return metadata;
    }
}
