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
/// Lightweight ControlNet model with reduced parameter count for faster inference.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ControlNet Lite reduces the encoder to approximately 25% of the full ControlNet's
/// parameters while maintaining acceptable control quality. Suitable for real-time
/// or resource-constrained applications.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is a smaller, faster version of ControlNet. It uses
/// fewer parameters so it runs quicker and uses less memory, at the cost of slightly
/// less precise control signal adherence.
/// </para>
/// <para>
/// Control path: a reduced ControlNet. Like a ControlNet it reads the noisy latent and the encoded control image and
/// adds zero-convolution residuals to the U-Net's skip connections and middle block (Zhang et al. 2023, section 3.3),
/// but instead of a full copy of the U-Net's encoder it runs one 3x3 convolution per encoder block at a quarter of the
/// U-Net's width and does not read the timestep or text. Its zero convolutions start at zero, so an untrained branch
/// leaves the base prediction unchanged.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a lightweight ControlNet for fast inference
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 4,
///     DefaultInferenceSteps = 15
/// };
///
/// // Generate with lightweight depth-guided control
/// var depthMap = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 512, 512 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNetLiteModel&lt;float&gt;(options: options, controlType: ControlType.Depth))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(depthMap);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Adding Conditional Control to Text-to-Image Diffusion Models", "https://arxiv.org/abs/2302.05543")]
public partial class ControlNetLiteModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_baseUNet);
        RegisterParameterComponent(_controlNet);
    }

    private const int LATENT_CHANNELS = 4;

    /// <summary>The VAE's spatial downsampling: the control image is this many times the latent's size.</summary>
    private const int CONTROL_VAE_SCALE_FACTOR = 8;

    private UNetNoisePredictor<T> _baseUNet;
    private StandardVAE<T> _vae;
    /// <summary>
    /// The light control branch: one convolution per U-Net encoder block at a quarter of the U-Net's width, reading the
    /// noisy latent and the control image, with zero convolutions into the U-Net's skips and middle block.
    /// </summary>
    private ControlFeaturePyramid<T> _controlNet;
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

    /// <summary>
    /// Initializes a new ControlNet Lite model.
    /// </summary>
    public ControlNetLiteModel(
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
            architecture: Architecture, inputChannels: LATENT_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 }, contextDim: 768, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS, baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, seed: seed);

        // Lite: no copy of the U-Net's residual and attention blocks, a quarter of its width.
        _controlNet = new ControlFeaturePyramid<T>(
            _baseUNet, ControlNetModel<T>.GetControlChannels(_controlType), readsLatent: true, widthDivisor: 4);
    }


    /// <summary>The light control branch.</summary>
    internal ControlFeaturePyramid<T> ControlNet => _controlNet;

    /// <summary>
    /// Generates an image whose structure follows <paramref name="controlImage"/>: the control path acts inside the
    /// noise predictor at every denoising step.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImage">The control image of the model's control type, [1, channels, height, width].</param>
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

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet-Lite",
            Version = "1.0",
            Description = "Lightweight ControlNet with ~25% parameters for faster inference",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "unet-controlnet-lite");
        metadata.SetProperty("base_model", "Stable Diffusion 1.5");
        metadata.SetProperty("text_encoder", "CLIP ViT-L/14");
        metadata.SetProperty("context_dim", 768);
        metadata.SetProperty("control_type", _controlType.ToString());
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", 7.5);
        return metadata;
    }
}
