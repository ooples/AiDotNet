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
/// ControlAR model combining autoregressive generation with spatial control.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ControlAR adapts ControlNet-style spatial conditioning for autoregressive image
/// generation models. It enables token-level control where spatial conditions are
/// mapped to discrete token sequences for AR model consumption.
/// </para>
/// <para>
/// <b>For Beginners:</b> While standard ControlNet works with diffusion models,
/// ControlAR brings the same "follow my reference image" capability to autoregressive
/// (token-based) image generators, bridging the two main approaches to image generation.
/// </para>
/// <para>
/// Reference: Li et al., "ControlAR: Controllable Image Generation with Autoregressive Models", 2024
/// </para>
/// <para>
/// Control path: ControlAR (Li et al. 2024) encodes the control image alone into a grid of control tokens aligned with
/// the image tokens and fuses each control token into the matching image token (by addition after a projection) inside
/// the generator, rather than prefilling them as extra sequence tokens. With this model's U-Net denoiser the control
/// tokens are computed on the latent grid, carried to each U-Net resolution by stride-2 convolutions, and fused through
/// zero-initialized 1x1 projections into the U-Net's skip connections and middle block. With the projections at zero, an
/// untrained control encoder leaves the base prediction unchanged.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlAR model for edge-guided image generation
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 16,
///     DefaultInferenceSteps = 30
/// };
///
/// // Generate an image guided by an edge map
/// var edgeMap = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 256, 256 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlARModel&lt;float&gt;(options: options, controlType: ControlType.Canny))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(edgeMap);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ControlAR: Controllable Image Generation with Autoregressive Models", "https://arxiv.org/abs/2410.02705", Year = 2024, Authors = "Li et al.")]
public partial class ControlARModel<T> : LatentDiffusionModelBase<T>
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

    private const int LATENT_CHANNELS = 16;

    /// <summary>The VAE's spatial downsampling: the control image is this many times the latent's size.</summary>
    private const int CONTROL_VAE_SCALE_FACTOR = 8;
    private const int AR_VOCAB_SIZE = 8192;

    private UNetNoisePredictor<T> _baseUNet;
    private StandardVAE<T> _vae;
    /// <summary>
    /// The control encoder: turns the control image into control tokens on the latent grid and, through zero-initialized
    /// projections, into per-level additions to the U-Net's features.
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

    public ControlARModel(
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
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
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
            attentionResolutions: new[] { 4, 2, 1 }, contextDim: 4096, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS, baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, seed: seed);
        // ControlAR's control encoder reads only the control image; half the U-Net's width keeps it light.
        _controlNet = new ControlFeaturePyramid<T>(
            _baseUNet, ControlNetModel<T>.GetControlChannels(_controlType), readsLatent: false, widthDivisor: 2);
    }


    /// <summary>The control encoder.</summary>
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
            Name = "ControlAR",
            Version = "1.0",
            Description = "Spatial control for autoregressive image generation via token-level conditioning",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "ar-controlnet");
        metadata.SetProperty("base_model", "Autoregressive Image Generator");
        metadata.SetProperty("context_dim", 4096);
        metadata.SetProperty("control_type", _controlType.ToString());
        metadata.SetProperty("ar_vocab_size", AR_VOCAB_SIZE);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", 7.5);
        return metadata;
    }
}
