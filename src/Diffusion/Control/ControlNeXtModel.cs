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
/// ControlNeXt model with improved efficiency and generalization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ControlNeXt improves upon ControlNet by using a more parameter-efficient architecture
/// with cross-normalization layers instead of a full encoder copy. This reduces memory
/// usage while improving generalization across different control types.
/// </para>
/// <para>
/// <b>For Beginners:</b> ControlNeXt is a newer, more efficient version of ControlNet.
/// It uses a smarter design that requires fewer parameters and less memory while
/// working just as well (or better) at following control signals.
/// </para>
/// <para>
/// Reference: Peng et al., "ControlNeXt: Powerful and Efficient Control for Image and Video Generation", 2024
/// </para>
/// <para>
/// Control path: ControlNeXt (Peng et al. 2024) replaces ControlNet's encoder copy with a light convolutional module on
/// the control image, whose output on the latent grid is added once to the U-Net's features, after its input
/// convolution. Cross normalization takes the place of zero convolutions: the control features are normalized and
/// rescaled to the U-Net features' mean and standard deviation before being added, scaled by the conditioning strength.
/// The module is not zero-initialized, so it changes the prediction from the start; a strength of zero leaves it
/// unchanged.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlNeXt model for efficient spatial control
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 4,
///     DefaultInferenceSteps = 20
/// };
///
/// // Guide image generation with a depth map
/// var depthMap = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 512, 512 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNeXtModel&lt;float&gt;(options: options, controlType: ControlType.Depth))
///     .Build(trainX, trainY);
/// var generated = result.Predict(depthMap);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ControlNeXt: Powerful and Efficient Control for Image and Video Generation", "https://arxiv.org/abs/2408.06070", Year = 2024, Authors = "Peng et al.")]
public partial class ControlNeXtModel<T> : LatentDiffusionModelBase<T>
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
    /// The ControlNeXt control module: a light convolutional network whose output is cross-normalized and added to the
    /// U-Net's features after its input convolution.
    /// </summary>
    private ControlNeXtModule<T> _controlNet;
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

    public ControlNeXtModel(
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
        _controlNet = new ControlNeXtModule<T>(_baseUNet, ControlNetModel<T>.GetControlChannels(_controlType));
    }


    /// <summary>The ControlNeXt control module.</summary>
    internal ControlNeXtModule<T> ControlNet => _controlNet;

    /// <summary>
    /// Generates an image whose structure follows <paramref name="controlImage"/>: the control path acts inside the
    /// noise predictor at every denoising step.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImage">The control image of the model's control type, [1, channels, height, width].</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width in pixels.</param>
    /// <param name="height">Output height in pixels.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 20.</param>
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
        var encoded = _controlNet.Encode(controlImage);
        // The authors' ControlNeXt-SD1.5/run_controlnext.py, line 83.
        return SampleWithNoisePrediction(
            prompt, negativePrompt,
            new[] { 1, LATENT_CHANNELS, height / CONTROL_VAE_SCALE_FACTOR, width / CONTROL_VAE_SCALE_FACTOR },
            InferenceSteps(numInferenceSteps, fallback: 20), guidanceScale, seed,
            (latents, timestep, conditioning) => _controlNet.PredictNoise(_baseUNet, latents, timestep, conditioning, encoded, conditioningStrength));
    }

    /// <summary>Predicts noise for one denoising step with the control path reading <paramref name="controlImage"/>.</summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> controlImage, double strength = 1.0)
    {
        var encoded = _controlNet.Encode(controlImage);
        return _controlNet.PredictNoise(_baseUNet, noisyLatent, timestep, conditioning, encoded, strength);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNeXt",
            Version = "1.0",
            Description = "Parameter-efficient control with cross-normalization for improved generalization",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "unet-controlnext");
        metadata.SetProperty("base_model", "Stable Diffusion 1.5");
        metadata.SetProperty("text_encoder", "CLIP ViT-L/14");
        metadata.SetProperty("context_dim", 768);
        metadata.SetProperty("control_type", _controlType.ToString());
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", 7.5);
        return metadata;
    }
}
