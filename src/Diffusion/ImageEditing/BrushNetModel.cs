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
/// BrushNet: fills the masked area of an image with a second network beside an unchanged Stable Diffusion 1.5.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The text-to-image U-Net is Stable Diffusion 1.5's and stays as it is. A second U-Net, a copy without attention, reads the noisy
/// latent, the latent of the image whose masked area is black, and the mask. What each of its layers computes goes through a 1x1
/// convolution that starts at zero and is added to the same layer of the first U-Net.
/// </para>
/// <para>
/// <b>For Beginners:</b> You give a photo, a mask that says which part to repaint, and a text. One network paints; the other looks
/// at the rest of the photo and tells it, layer by layer, what the new part has to fit to.
/// </para>
/// <para>
/// Training changes only the second network, as in the official code, so the model needs a trained U-Net to start from:
/// pass one as <c>predictor</c>, or set <see cref="BrushNetOptions{T}.TrainBaseNetwork"/> to train both.
/// </para>
/// <para>
/// Defaults of the official pipeline: 50 steps, guidance 7.5, conditioning scale 1. The weights are for 512 x 512 images.
/// Compared with the official code (TencentARC/BrushNet) at a small size: predictions, starting weights, loss and gradients.
/// </para>
/// <para>
/// Reference: Ju et al., "BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var model = new BrushNetModel&lt;float&gt;(predictor: trainedUNet, vae: trainedVae, conditioner: textEncoder);
/// var images = new DiffusionImageConditions&lt;float&gt; { SourceImage = photo, Mask = mask };
/// var result = model.GenerateFromImages(images, "a wooden bench");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Inpainting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion", "https://arxiv.org/abs/2403.06976", Year = 2024, Authors = "Ju et al.")]
public partial class BrushNetModel<T> : LatentDiffusionModelBase<T>, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order. The denoiser holds both networks.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_denoiser);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 4;
    private const int BRUSHNET_CONTEXT_DIM = 768;
    private const double DEFAULT_GUIDANCE = 7.5;

    private StandardVAE<T> _vae;
    // The text-to-image network and the one that reads the masked image.
    private BrushNetNoisePredictor<T> _denoiser;
    // The constructor argument, which a copy of the model is built with. Its weights belong to the denoiser.
    [Scratch]
    private UNetNoisePredictor<T> _predictor;
    private readonly IConditioningModule<T>? _conditioner;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _denoiser;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    public BrushNetModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new BrushNetOptions<T> { TrainTimesteps = 1000, BetaStart = 0.00085, BetaEnd = 0.012, BetaSchedule = BetaSchedule.ScaledLinear, DefaultInferenceSteps = 50 },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()), architecture)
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
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: [4, 2, 1], contextDim: BRUSHNET_CONTEXT_DIM, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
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
        _denoiser.TakeInitialization(((BrushNetModel<T>)source)._denoiser);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "BrushNet",
            Version = "1.0",
            Description = "Dual-branch plug-and-play inpainting with dense per-layer conditioning",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "dual-branch-sd15-inpainting");
        m.SetProperty("base_model", "Stable Diffusion 1.5");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("context_dim", BRUSHNET_CONTEXT_DIM);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("conditioning", "dual-branch-per-layer-injection");
        return m;
    }
}
