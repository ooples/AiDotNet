using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// ControlNet Union model for unified multi-condition image generation with a single ControlNet.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ControlNet Union combines multiple control conditions (depth, canny, pose, normal, scribble,
/// lineart, segmentation, tile) into a single ControlNet model. Instead of loading separate
/// ControlNets for each condition type, one unified model handles all conditions via
/// task-specific routing tokens.
/// </para>
/// <para>
/// Architecture components:
/// <list type="bullet">
/// <item><description>The SDXL base U-Net (320 base channels, [1,2,4], transformer depths [1,2,10], 2048-dim context,
/// added size and pooled-text conditions)</description></item>
/// <item><description>One SDXL ControlNet (a copy of the U-Net's encoder, its added-condition embedding, the control-image
/// embedding and zero convolutions) shared by every control type</description></item>
/// <item><description>The union layers of diffusers' ControlNetUnionModel (xinsir/controlnet-union-sdxl-1.0): a task
/// embedding per control type, one transformer block over the control and latent features, a zero-initialized
/// per-channel projection, and the control-type embedding added to the time embedding</description></item>
/// <item><description>SDXL VAE with 0.13025 latent scale factor</description></item>
/// <item><description>Euler discrete scheduler for efficient inference</description></item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> ControlNet Union is an all-in-one control model that replaces 8+ separate ControlNets.
///
/// How ControlNet Union works:
/// 1. A condition image (depth map, canny edges, pose, etc.) is provided as input
/// 2. A task routing token tells the model which condition type is being used
/// 3. The unified ControlNet encoder processes the condition with task-specific pathways
/// 4. ControlNet features are injected into the SDXL U-Net via skip connections
/// 5. The U-Net generates the final image guided by both text prompt and spatial condition
///
/// Supported conditions:
/// - Canny edges, depth maps, normal maps
/// - OpenPose skeleton, segmentation maps
/// - Scribbles, line art
/// - Low-quality image tile upscaling
///
/// When to use ControlNet Union:
/// - Multiple control types without loading multiple models
/// - Memory-efficient multi-condition pipeline
/// - Mixed-condition generation in a single forward pass
/// - SDXL-resolution (1024x1024) controlled generation
///
/// Limitations:
/// - SDXL-only (not compatible with SD 1.5)
/// - Slightly lower per-condition quality than specialized ControlNets
/// - Task routing adds small overhead
/// - Limited to supported condition types
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: ControlNet with task routing tokens
/// - Base U-Net: SDXL (320 base channels, [1,2,4] multipliers)
/// - Cross-attention: 2048-dim (dual text encoder)
/// - Conditions: 6 control types (pose; depth; soft edge, HED and scribble; canny, line art and MLSD; normal;
///   segmentation)
/// - Default resolution: 1024x1024
/// - Scheduler: Euler discrete
/// - Replaces: 8+ individual ControlNets
///
/// Reference: Xinsong Zhang, "ControlNet++/Union", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var controlNetUnion = new ControlNetUnionModel&lt;float&gt;();
/// var image = controlNetUnion.GenerateWithControl(
///     prompt: "A beautiful landscape painting",
///     controlImage: depthMap,
///     controlType: ControlType.Depth,
///     width: 1024, height: 1024,
///     numInferenceSteps: 25);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ControlNet++: Improving Conditional Controls with Efficient Consistency Feedback", "https://arxiv.org/abs/2404.07987")]
public partial class ControlNetUnionModel<T> : LatentDiffusionModelBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order: the U-Net, the ControlNet copy, the union layers, the
    /// VAE.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_controlNet);
        RegisterParameterComponent(_fuser);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>Default output width.</summary>
    public const int DefaultWidth = 1024;
    /// <summary>Default output height.</summary>
    public const int DefaultHeight = 1024;
    private const int LATENT_CHANNELS = 4;
    private const int CROSS_ATTENTION_DIM = 2048;
    private const int BASE_CHANNELS = 320;
    private const int VAE_SCALE_FACTOR = 8;
    private const double DEFAULT_GUIDANCE_SCALE = 7.5;

    /// <summary>The union transformer's attention heads (diffusers' num_trans_head).</summary>
    private const int UNION_HEADS = 8;

    /// <summary>
    /// The control types of each of the six union slots (xinsir/controlnet-union-sdxl-1.0): openpose; depth;
    /// hed/pidi/scribble/ted; canny/lineart/anime_lineart/mlsd; normal; segment.
    /// </summary>
    private static readonly ControlType[][] ControlSlots =
    {
        new[] { ControlType.Pose },
        new[] { ControlType.Depth },
        new[] { ControlType.Hed, ControlType.SoftEdge, ControlType.Scribble },
        new[] { ControlType.Canny, ControlType.LineArt, ControlType.Mlsd },
        new[] { ControlType.Normal },
        new[] { ControlType.Segmentation },
    };

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _unet;
    private ControlNetBranch<T> _controlNet;
    private ControlNetUnionFuser<T> _fuser;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    internal ControlNetBranch<T> ControlNet => _controlNet;

    internal ControlNetUnionFuser<T> UnionLayers => _fuser;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new ControlNet-Union model with the SDXL base U-Net and VAE.
    /// </summary>
    /// <param name="architecture">Optional neural network architecture.</param>
    /// <param name="options">Optional diffusion options.</param>
    /// <param name="scheduler">Optional scheduler (Euler discrete by default).</param>
    /// <param name="unet">Optional custom U-Net; the ControlNet copies its encoder.</param>
    /// <param name="vae">Optional custom VAE.</param>
    /// <param name="conditioner">Optional text encoder.</param>
    /// <param name="seed">Optional random seed.</param>
    public ControlNetUnionModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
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
            scheduler ?? new EulerDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(unet, vae, seed);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_unet), nameof(_controlNet), nameof(_fuser), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? unet, StandardVAE<T>? vae, int? seed)
    {
        int baseChannels = PredictorSize.BaseChannels ?? BASE_CHANNELS;
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS, baseChannels: baseChannels,
            channelMultipliers: new[] { 1, 2, 4 }, numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2 }, contextDim: CROSS_ATTENTION_DIM, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: new[] { 1, 2, 10 },
            addEmbeddingInputDim: UNetNoisePredictor<T>.SdxlAddEmbeddingInputDimFor(baseChannels));

        // One ControlNet for every control type; control images are RGB renderings of their condition.
        _controlNet = new ControlNetBranch<T>(_unet, hintChannels: 3);
        _fuser = new ControlNetUnionFuser<T>(
            _unet.BaseChannels, UNION_HEADS, ControlSlots.Length, _unet.TimeEmbeddingDim, seed);

        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentScaleFactor: 0.13025, seed: seed);
    }

    #endregion

    #region Generation Methods

    // num_inference_steps of the official controlnet_union_test_*.py.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 30;

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(string prompt, string? negativePrompt = null,
        int width = DefaultWidth, int height = DefaultHeight, int? numInferenceSteps = null,
        double? guidanceScale = null, int? seed = null)
        => base.GenerateFromText(prompt, negativePrompt, width, height, numInferenceSteps,
            guidanceScale ?? DEFAULT_GUIDANCE_SCALE, seed);

    /// <summary>
    /// Generates an image guided by one control image.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImage">The control image [B, 3, H, W] (an RGB rendering of the condition).</param>
    /// <param name="controlType">The control type of the image.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width.</param>
    /// <param name="height">Output height.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 30.</param>
    /// <param name="guidanceScale">Guidance scale, or null for the default.</param>
    /// <param name="conditioningStrength">The scale of the ControlNet's residuals.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithControl(
        string prompt,
        Tensor<T> controlImage,
        ControlType controlType,
        string? negativePrompt = null,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
        => GenerateWithMultiControl(
            prompt, new[] { controlImage }, new[] { controlType }, negativePrompt, width, height, InferenceSteps(numInferenceSteps),
            guidanceScale, conditioningStrength, seed);

    /// <summary>
    /// Generates an image guided by several control images of different types at once, fused by the union layers.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImages">The control images, each [B, 3, H, W].</param>
    /// <param name="controlTypes">The control type of each image.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width.</param>
    /// <param name="height">Output height.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 30.</param>
    /// <param name="guidanceScale">Guidance scale, or null for the default.</param>
    /// <param name="conditioningStrength">The scale of the ControlNet's residuals.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithMultiControl(
        string prompt,
        Tensor<T>[] controlImages,
        ControlType[] controlTypes,
        string? negativePrompt = null,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
    {
        var (controls, typeEmbedding) = EncodeControls(controlImages, controlTypes);
        // The authors' controlnet_union_test_openpose.py, line 68, through PublishedInferenceSteps.
        return SampleWithNoisePrediction(
            prompt, negativePrompt,
            new[] { 1, LATENT_CHANNELS, height / VAE_SCALE_FACTOR, width / VAE_SCALE_FACTOR },
            InferenceSteps(numInferenceSteps), guidanceScale ?? DEFAULT_GUIDANCE_SCALE, seed,
            (latents, timestep, conditioning) => PredictNoise(
                latents, timestep, conditioning, controls, typeEmbedding, conditioningStrength));
    }

    /// <summary>Predicts noise for <paramref name="noisyLatent"/> under the given control images.</summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T>[] controlImages, ControlType[] controlTypes,
        double strength = 1.0)
    {
        var (controls, typeEmbedding) = EncodeControls(controlImages, controlTypes);
        return PredictNoise(noisyLatent, timestep, conditioning, controls, typeEmbedding, strength);
    }

    private Tensor<T> PredictNoise(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning,
        IReadOnlyList<(Tensor<T> Features, int Type)> controls, Tensor<T> typeEmbedding, double strength)
    {
        // diffusers: the copy's input features plus, per control, its embedded image shifted by its fused token.
        var addition = _fuser.Fuse(_controlNet.InputFeatures(noisyLatent), controls);
        return _controlNet.PredictNoise(_unet, noisyLatent, timestep, conditioning, addition, strength, typeEmbedding);
    }

    private (List<(Tensor<T> Features, int Type)> Controls, Tensor<T> TypeEmbedding) EncodeControls(
        Tensor<T>[] controlImages, ControlType[] controlTypes)
    {
        if (controlImages is null) throw new ArgumentNullException(nameof(controlImages));
        if (controlTypes is null) throw new ArgumentNullException(nameof(controlTypes));
        if (controlImages.Length == 0 || controlImages.Length != controlTypes.Length)
            throw new ArgumentException("Give one control type for each control image, and at least one image.", nameof(controlTypes));

        var active = new T[ControlSlots.Length];
        var controls = new List<(Tensor<T> Features, int Type)>(controlImages.Length);
        for (int i = 0; i < controlImages.Length; i++)
        {
            int slot = Array.FindIndex(ControlSlots, types => Array.IndexOf(types, controlTypes[i]) >= 0);
            if (slot < 0)
                throw new ArgumentException(
                    $"ControlNet-Union supports {string.Join(", ", ControlSlots.SelectMany(types => types))}; not {controlTypes[i]}.",
                    nameof(controlTypes));
            active[slot] = NumOps.One;
            controls.Add((_controlNet.EncodeHint(controlImages[i]), slot));
        }

        var typeEmbedding = _fuser.ControlTypeEmbedding(new Tensor<T>(new[] { 1, ControlSlots.Length }, new Vector<T>(active)));
        return (controls, typeEmbedding);
    }

    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => _controlNet.IsInitialized = ((ControlNetUnionModel<T>)source)._controlNet.IsInitialized;

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet Union",
            Version = "1.0",
            Description = "ControlNet Union all-in-one multi-condition control model for SDXL",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "controlnet-union-task-routing");
        metadata.SetProperty("supported_conditions", "pose,depth,hed,softedge,scribble,canny,lineart,mlsd,normal,segmentation");
        metadata.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        metadata.SetProperty("base_channels", BASE_CHANNELS);
        metadata.SetProperty("base_model", "SDXL");
        metadata.SetProperty("default_resolution", DefaultWidth);
        metadata.SetProperty("control_types", ControlSlots.Length);
        metadata.SetProperty("task_routing", true);
        metadata.SetProperty("scheduler", "Euler-discrete");
        metadata.SetProperty("vae_scale_factor", 0.13025);
        return metadata;
    }

    #endregion
}
