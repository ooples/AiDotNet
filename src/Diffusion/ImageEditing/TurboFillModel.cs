using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Control;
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
/// TurboFill: fills the masked area of an image in four steps, with an adapter beside a few-step SDXL.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The text-to-image network is SDXL distilled to four steps (DMD2) and stays as it is. The adapter is BrushNet's second network at
/// SDXL's size: it reads the noisy latent, the latent of the image whose masked area is black, and the mask, and adds to every layer.
/// </para>
/// <para>
/// <b>For Beginners:</b> Inpainting models usually need 20 to 50 steps per image. TurboFill starts from a network that already paints in
/// four steps and adds one that shows it the rest of the photo.
/// </para>
/// <para>
/// Generate with four steps: they are the timesteps 999, 749, 499 and 249 the network was distilled for. It takes no guidance.
/// Training is not built yet and throws: the paper trains the adapter against a discriminator, and the plain diffusion loss
/// gives blurry results (its figure 2). The authors published neither code nor weights, so the model is checked against the paper only.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var model = new TurboFillModel&lt;float&gt;(predictor: distilledSdxlUNet, vae: trainedVae, conditioner: textEncoders);
/// var images = new DiffusionImageConditions&lt;float&gt; { SourceImage = photo, Mask = mask };
/// var result = model.GenerateFromImages(images, "a wooden bench", numInferenceSteps: 4);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Inpainting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TurboFill: Adapting Few-step Text-to-image Model for Fast Image Inpainting", "https://arxiv.org/abs/2504.00996")]
public partial class TurboFillModel<T> : LatentDiffusionModelBase<T>, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order. The denoiser holds both networks.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_denoiser);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 4;
    private const int SDXL_CONTEXT_DIM = 2048;
    private const double DEFAULT_GUIDANCE = 0.0;
    private const int DEFAULT_STEPS = 4;

    private StandardVAE<T> _vae;
    // The text-to-image network and the one that reads the masked image.
    private BrushNetNoisePredictor<T> _denoiser;
    // The constructor argument, which a copy of the model is built with. Its weights belong to the denoiser.
    [Scratch]
    private UNetNoisePredictor<T> _predictor;
    private readonly IConditioningModule<T>? _conditioner;

    // The paper samples with four steps.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => DEFAULT_STEPS;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _denoiser;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    public TurboFillModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new BrushNetOptions<T> { TrainTimesteps = 1000, BetaStart = 0.00085, BetaEnd = 0.012, BetaSchedule = BetaSchedule.ScaledLinear, DefaultInferenceSteps = 4 },
            scheduler ?? new LCMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion(), originalInferenceSteps: 1000), architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae), nameof(_denoiser))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: LATENT_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: [1, 2, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: [4, 2], contextDim: SDXL_CONTEXT_DIM, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: UNetNoisePredictor<T>.SdxlTransformerLayersPerBlock,
            addEmbeddingInputDim: UNetNoisePredictor<T>.SdxlAddEmbeddingInputDimFor(PredictorSize.BaseChannels ?? 320));
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.13025,
            seed: seed);
        if (_predictor.InputChannels != LATENT_CHANNELS)
            throw new ArgumentException(
                $"The text-to-image U-Net reads only the noisy latent, {LATENT_CHANNELS} channels; got one for {_predictor.InputChannels}. "
                + "The model adds the network that reads the mask itself.", nameof(predictor));
        _denoiser = new BrushNetNoisePredictor<T>(_predictor, new BrushNetBranch<T>(_predictor),
            DiffusionOptions as BrushNetOptions<T> ?? new BrushNetOptions<T>(DiffusionOptions));
    }

    /// <summary>A clone of a used model must not start its second network again from the U-Net's weights.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source) =>
        _denoiser.TakeInitialization(((TurboFillModel<T>)source)._denoiser);

    /// <inheritdoc />
    private protected override void PrepareTrainingParameters() => throw new NotSupportedException(
        "Training TurboFill is not built yet. The paper trains the adapter against a discriminator (arXiv:2504.00996); the diffusion loss "
        + $"alone gives blurry images. Generating works. To train a second network with the diffusion loss, use {nameof(BrushNetModel<T>)}.");

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "TurboFill",
            Version = "1.0",
            Description = "Four-step inpainting with an adapter beside a distilled SDXL",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "dual-branch-sdxl-inpainting");
        m.SetProperty("base_model", "SDXL, distilled to four steps (DMD2)");
        m.SetProperty("text_encoder_1", "CLIP ViT-L/14");
        m.SetProperty("text_encoder_2", "OpenCLIP ViT-G/14");
        m.SetProperty("context_dim", SDXL_CONTEXT_DIM);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("default_steps", DEFAULT_STEPS);
        m.SetProperty("default_resolution", 1024);
        return m;
    }
}
