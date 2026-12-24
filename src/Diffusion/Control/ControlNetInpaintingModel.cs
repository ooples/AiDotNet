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

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// ControlNet Inpainting model with mask-aware conditioning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Specialized ControlNet for inpainting that takes both a control image and a binary
/// mask as input. The mask indicates which regions to regenerate while the control
/// signal guides the structure of the inpainted content.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model erases part of an image (marked by a mask) and
/// fills it in with new content that matches a control signal. For example, you could
/// erase a person from a photo and use an edge map to guide what replaces them.
/// </para>
/// <para>
/// Control path: a ControlNet (Zhang et al. 2023) built for this model's U-Net. A trainable copy of the U-Net's encoder
/// and middle block reads the noisy latent, timestep and text plus the encoded control image; its outputs pass through
/// zero-initialized 1x1 convolutions and are added to the U-Net's skip connections and middle block, scaled by the
/// conditioning strength. The copy starts from the U-Net's weights and the zero convolutions at zero, so an untrained
/// ControlNet leaves the base prediction unchanged.
/// Here the U-Net is the inpainting U-Net (nine input channels: noisy latent, mask, masked-image latent), so the
/// ControlNet's copy reads the same nine channels. The control image is a map of the model's control type.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlNet inpainting model
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 4,
///     DefaultInferenceSteps = 30
/// };
///
/// // Inpaint masked regions guided by a control image
/// var imageWithMask = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 5, 64, 64 }); // 4 latent + 1 mask
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNetInpaintingModel&lt;float&gt;(options: options, controlType: ControlType.Canny))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(imageWithMask);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Inpainting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Adding Conditional Control to Text-to-Image Diffusion Models", "https://arxiv.org/abs/2302.05543")]
public partial class ControlNetInpaintingModel<T> : LatentDiffusionModelBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_baseUNet);
        RegisterParameterComponent(_vae);
        RegisterParameterComponent(_controlNet);
    }

    private const int LATENT_CHANNELS = 4;
    private const int INPAINT_EXTRA_CHANNELS = 5; // 4 latent + 1 mask

    private UNetNoisePredictor<T> _baseUNet;
    private StandardVAE<T> _vae;
    /// <summary>
    /// The ControlNet: a trainable copy of the U-Net's encoder and middle block whose zero-convolution outputs are added
    /// to the U-Net's skip connections and middle block (Zhang et al. 2023, sections 3.2-3.3).
    /// </summary>
    private ControlNetBranch<T> _controlNet;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly ControlType _controlType;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _baseUNet;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    public ControlNetInpaintingModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? baseUNet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        ControlType controlType = ControlType.Canny,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _controlType = controlType;
        _conditioner = conditioner;
        InitializeLayers(baseUNet, vae, seed);
    }

    [MemberNotNull(nameof(_baseUNet), nameof(_vae), nameof(_controlNet))]
    private void InitializeLayers(UNetNoisePredictor<T>? baseUNet, StandardVAE<T>? vae, int? seed)
    {
        _baseUNet = baseUNet ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: LATENT_CHANNELS + INPAINT_EXTRA_CHANNELS,
            outputChannels: LATENT_CHANNELS, baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: new[] { 4, 2, 1 }, contextDim: 768, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS, baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, seed: seed);
        _controlNet = new ControlNetBranch<T>(_baseUNet, ControlNetModel<T>.GetControlChannels(_controlType));
    }


    /// <summary>The ControlNet that reads the control image.</summary>
    internal ControlNetBranch<T> ControlNet => _controlNet;

    /// <summary>
    /// Inpaints the masked region of <paramref name="inputImage"/> following <paramref name="controlImage"/>: the
    /// inpainting U-Net reads the noisy latent with the latent mask and the masked image's latent, and the ControlNet's
    /// residuals act inside it at every denoising step.
    /// </summary>
    /// <param name="inputImage">The image to inpaint, [1, 3, height, width].</param>
    /// <param name="mask">The mask, [1, 1, height, width]: 1 where the image is regenerated, 0 where it is kept.</param>
    /// <param name="controlImage">
    /// The control image of the model's control type at the image's size, [1, channels, height, width].
    /// </param>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default.</param>
    /// <param name="conditioningStrength">How strongly the control acts (the scale of its residuals; 0 turns it off).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The inpainted image.</returns>
    public virtual Tensor<T> InpaintWithControl(
        Tensor<T> inputImage,
        Tensor<T> mask,
        Tensor<T> controlImage,
        string prompt,
        string? negativePrompt = null,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
    {
        if (inputImage is null) throw new ArgumentNullException(nameof(inputImage));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (inputImage.Shape.Length != 4 || mask.Shape.Length != 4 || mask.Shape[1] != 1
            || mask.Shape[0] != inputImage.Shape[0] || mask.Shape[2] != inputImage.Shape[2] || mask.Shape[3] != inputImage.Shape[3])
            throw new ArgumentException(
                $"The mask must be [batch, 1, height, width] matching the image [{string.Join(", ", inputImage.Shape)}]; " +
                $"got [{string.Join(", ", mask.Shape)}].", nameof(mask));

        // Stable Diffusion inpainting: the U-Net reads [noisy latent, mask, latent of the image with the masked region removed].
        var maskedLatents = EncodeToLatent(MaskImage(inputImage, mask), sampleMode: false);
        var latentShape = new[] { maskedLatents.Shape[0], LATENT_CHANNELS, maskedLatents.Shape[2], maskedLatents.Shape[3] };
        var latentMask = ResizeMaskToLatent(mask, latentShape);
        var encoded = _controlNet.EncodeHint(controlImage);
        return SampleWithNoisePrediction(
            prompt, negativePrompt, latentShape, InferenceSteps(numInferenceSteps), guidanceScale, seed,
            (latents, timestep, conditioning) => _controlNet.PredictNoise(
                _baseUNet, InpaintingInput(latents, latentMask, maskedLatents), timestep, conditioning, encoded,
                conditioningStrength));
    }

    /// <summary>The inpainting U-Net's input: the noisy latent, the latent mask and the masked image's latent.</summary>
    internal Tensor<T> InpaintingInput(Tensor<T> latents, Tensor<T> latentMask, Tensor<T> maskedImageLatents)
        => Engine.TensorConcatenate<T>(new[] { latents, latentMask, maskedImageLatents }, axis: 1);

    /// <summary>The image with the masked region set to zero: image * (1 - mask).</summary>
    private Tensor<T> MaskImage(Tensor<T> image, Tensor<T> mask)
    {
        var keep = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(mask, NumOps.Negate(NumOps.One)), NumOps.One);
        return Engine.TensorMultiply(image, Engine.TensorBroadcastTo(keep, image.Shape.ToArray()));
    }

    /// <summary>
    /// Predicts noise for one denoising step: <paramref name="unetInput"/> is the inpainting U-Net's input (see
    /// <see cref="InpaintingInput"/>), and the ControlNet reads <paramref name="controlImage"/>.
    /// </summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> unetInput, int timestep, Tensor<T>? conditioning, Tensor<T> controlImage, double strength = 1.0)
        => _controlNet.PredictNoise(_baseUNet, unetInput, timestep, conditioning, _controlNet.EncodeHint(controlImage), strength);

    /// <summary>
    /// Carries the ControlNet's initialized state to a clone: the weights move through the base clone, but the copy is
    /// taken from the base on first use, and a clone of a trained model must not replace its weights with the base's.
    /// </summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => _controlNet.IsInitialized = ((ControlNetInpaintingModel<T>)source)._controlNet.IsInitialized;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet-Inpainting",
            Version = "1.0",
            Description = "Mask-aware ControlNet inpainting with control signal guidance",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "unet-controlnet-inpainting");
        metadata.SetProperty("base_model", "Stable Diffusion 1.5");
        metadata.SetProperty("text_encoder", "CLIP ViT-L/14");
        metadata.SetProperty("context_dim", 768);
        metadata.SetProperty("control_type", _controlType.ToString());
        metadata.SetProperty("inpaint_extra_channels", INPAINT_EXTRA_CHANNELS);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", 7.5);
        return metadata;
    }
}
