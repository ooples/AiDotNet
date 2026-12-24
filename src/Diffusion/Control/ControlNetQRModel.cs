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
/// ControlNet QR model specialized for embedding QR codes in generated artwork.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Specialized ControlNet fine-tuned for QR code pattern control. Trained to
/// embed scannable QR codes into aesthetically pleasing generated images while
/// maintaining QR readability.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model generates beautiful artwork that secretly
/// contains a working QR code. When you scan the generated image with a QR reader,
/// it works as a real QR code, but the image looks like art rather than a plain barcode.
/// </para>
/// <para>
/// Control path: a ControlNet (Zhang et al. 2023) built for this model's U-Net. A trainable copy of the U-Net's encoder
/// and middle block reads the noisy latent, timestep and text plus the encoded control image; its outputs pass through
/// zero-initialized 1x1 convolutions and are added to the U-Net's skip connections and middle block, scaled by the
/// conditioning strength. The copy starts from the U-Net's weights and the zero convolutions at zero, so an untrained
/// ControlNet leaves the base prediction unchanged.
/// The control image is the single-channel QR code pattern.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlNet QR model for artistic QR code generation
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 4,
///     DefaultInferenceSteps = 30
/// };
///
/// // Generate artwork with embedded QR code
/// var qrPattern = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 768, 768 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNetQRModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var artisticQR = result.Predict(qrPattern);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Adding Conditional Control to Text-to-Image Diffusion Models", "https://arxiv.org/abs/2302.05543")]
public partial class ControlNetQRModel<T> : LatentDiffusionModelBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_baseUNet);
        RegisterParameterComponent(_controlNet);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 4;

    /// <summary>The VAE's spatial downsampling: the control image is this many times the latent's size.</summary>
    private const int CONTROL_VAE_SCALE_FACTOR = 8;
    private const double DEFAULT_GUIDANCE = 10.0;

    private UNetNoisePredictor<T> _baseUNet;
    private StandardVAE<T> _vae;
    /// <summary>
    /// The ControlNet: a trainable copy of the U-Net's encoder and middle block whose zero-convolution outputs are added
    /// to the U-Net's skip connections and middle block (Zhang et al. 2023, sections 3.2-3.3).
    /// </summary>
    private ControlNetBranch<T> _controlNet;
    private readonly IConditioningModule<T>? _conditioner;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _baseUNet;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    /// <summary>
    /// Initializes a new ControlNet QR model.
    /// </summary>
    public ControlNetQRModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? baseUNet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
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
        _conditioner = conditioner;
        InitializeLayers(baseUNet, vae, seed);
    }

    [MemberNotNull(nameof(_baseUNet), nameof(_vae), nameof(_controlNet))]
    private void InitializeLayers(UNetNoisePredictor<T>? baseUNet, StandardVAE<T>? vae, int? seed)
    {
        _baseUNet = baseUNet ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: LATENT_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 }, contextDim: 768, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS, baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, seed: seed);

        _controlNet = new ControlNetBranch<T>(_baseUNet, hintChannels: 3);
    }


    /// <summary>The ControlNet that reads the control image.</summary>
    internal ControlNetBranch<T> ControlNet => _controlNet;

    /// <summary>
    /// Generates an image whose structure follows <paramref name="controlImage"/>: the control path acts inside the
    /// noise predictor at every denoising step.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImage">The QR code pattern, one channel, [1, 1, height, width].</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width in pixels.</param>
    /// <param name="height">Output height in pixels.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default.</param>
    /// <param name="conditioningStrength">How strongly the control acts (the scale of its contribution; 0 turns it off).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithControl(
        string prompt,
        Tensor<T> controlImage,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
    {
        var encoded = _controlNet.EncodeHint(controlImage);
        return SampleWithNoisePrediction(
            prompt, negativePrompt,
            new[] { 1, LATENT_CHANNELS, height / CONTROL_VAE_SCALE_FACTOR, width / CONTROL_VAE_SCALE_FACTOR },
            InferenceSteps(numInferenceSteps), guidanceScale, seed,
            (latents, timestep, conditioning) => _controlNet.PredictNoise(_baseUNet, latents, timestep, conditioning, encoded, conditioningStrength));
    }

    /// <summary>Predicts noise for one denoising step with the control path reading <paramref name="controlImage"/>.</summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> controlImage, double strength = 1.0)
    {
        var encoded = _controlNet.EncodeHint(controlImage);
        return _controlNet.PredictNoise(_baseUNet, noisyLatent, timestep, conditioning, encoded, strength);
    }

    /// <summary>
    /// Carries the ControlNet's initialized state to a clone: the weights move through the base clone, but the copy is
    /// taken from the base on first use, and a clone of a trained model must not replace its weights with the base's.
    /// </summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => _controlNet.IsInitialized = ((ControlNetQRModel<T>)source)._controlNet.IsInitialized;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet-QR",
            Version = "1.0",
            Description = "ControlNet specialized for embedding QR codes in generated artwork",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "unet-controlnet-qr");
        metadata.SetProperty("base_model", "Stable Diffusion 1.5");
        metadata.SetProperty("text_encoder", "CLIP ViT-L/14");
        metadata.SetProperty("context_dim", 768);
        metadata.SetProperty("control_type", ControlType.QR.ToString());
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", DEFAULT_GUIDANCE);
        return metadata;
    }
}
