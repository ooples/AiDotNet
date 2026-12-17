using System.Diagnostics.CodeAnalysis;
using AiDotNet.ActivationFunctions;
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
/// ControlNet model for adding spatial conditioning to diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ControlNet enables fine-grained spatial control over image generation by adding
/// additional conditioning signals such as edge maps, depth maps, pose keypoints,
/// segmentation masks, and more. It works by creating a trainable copy of the
/// encoder blocks that process the control signal.
/// </para>
/// <para>
/// <b>For Beginners:</b> ControlNet is like giving the AI artist a reference sketch
/// or blueprint to follow while creating an image.
///
/// Supported control types:
/// - Canny edges: Outline/edge detection of shapes
/// - Depth maps: 3D depth information
/// - Pose keypoints: Human body positions (OpenPose)
/// - Segmentation: Region/object boundaries
/// - Normal maps: Surface orientation
/// - Scribbles: Simple user drawings
/// - Line art: Clean line drawings
///
/// How it works:
/// 1. You provide a control image (e.g., edge map of a house)
/// 2. ControlNet encodes this control signal
/// 3. The encoded control guides the diffusion process
/// 4. Result: Generated image follows the control structure
///
/// Example use cases:
/// - "Draw a Victorian house" + edge map = house in exact shape
/// - "Dancing woman" + pose skeleton = person in exact pose
/// - "Forest scene" + depth map = correct 3D perspective
/// </para>
/// <para>
/// Technical details:
/// - A trainable copy of the U-Net's encoder and middle block reads the noisy latent, timestep, text and control image
/// - Its outputs pass through zero-initialized 1x1 convolutions and are added to the locked U-Net's skip connections
///   and middle block, so the control acts inside the U-Net (an untrained ControlNet changes nothing)
/// - Can be combined: multi-ControlNet stacking (residuals of several ControlNets are summed)
/// - Supports conditioning strength adjustment (0-1)
///
/// Reference: Zhang et al., "Adding Conditional Control to Text-to-Image Diffusion Models", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlNet model
/// var controlNet = new ControlNetModel&lt;float&gt;(
///     controlType: ControlType.Canny);
///
/// // Generate with edge control
/// var edgeMap = new Tensor&lt;float&gt;([1, 3, 512, 512]);    // your Canny edge image
/// var image = controlNet.GenerateWithControl(
///     prompt: "A beautiful Victorian house",
///     controlImage: edgeMap,
///     conditioningStrength: 1.0);
///
/// // Multi-control generation
/// var depthMap = new Tensor&lt;float&gt;([1, 3, 512, 512]);   // your depth map
/// var imageMulti = controlNet.GenerateWithMultiControl(
///     prompt: "Forest landscape",
///     controlImages: new[] { edgeMap, depthMap },
///     controlTypes: new[] { ControlType.Canny, ControlType.Depth },
///     conditioningStrengths: new[] { 0.8, 0.6 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Adding Conditional Control to Text-to-Image Diffusion Models", "https://arxiv.org/abs/2302.05543", Year = 2023, Authors = "Zhang et al.")]
public partial class ControlNetModel<T> : LatentDiffusionModelBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_baseUNet);
        RegisterParameterComponent(_controlNet);
        foreach (var type in _additionalControlTypes)
            RegisterParameterComponent($"controlnet/{type}", _additionalControlNets[type]);
    }

    #region Constants

    /// <summary>
    /// Standard ControlNet latent channels.
    /// </summary>
    /// <remarks>
    /// 4 latent channels matching the standard SD 1.5 VAE architecture.
    /// </remarks>
    private const int CN_LATENT_CHANNELS = 4;

    /// <summary>
    /// Standard VAE scale factor.
    /// </summary>
    /// <remarks>
    /// 8x spatial downsampling from pixel space to latent space.
    /// </remarks>
    private const int CN_VAE_SCALE_FACTOR = 8;

    #endregion

    #region Fields

    /// <summary>
    /// The base noise predictor (U-Net).
    /// </summary>
    private UNetNoisePredictor<T> _baseUNet;

    /// <summary>
    /// The ControlNet for this model's control type: the trainable encoder copy, control-image encoder and zero
    /// convolutions (Zhang et al. 2023, section 3.2).
    /// </summary>
    private ControlNetBranch<T> _controlNet;

    /// <summary>
    /// The further control types this model holds a ControlNet for (Multi-ControlNet), without the primary type.
    /// </summary>
    private readonly ControlType[] _additionalControlTypes;

    /// <summary>
    /// The ControlNets for <see cref="_additionalControlTypes"/>. Built with the model, so they are part of its
    /// parameters: saved, loaded and cloned with it.
    /// </summary>
    private Dictionary<ControlType, ControlNetBranch<T>> _additionalControlNets;

    /// <summary>
    /// The VAE for encoding/decoding.
    /// </summary>
    private StandardVAE<T> _vae;

    /// <summary>
    /// The conditioning module for text encoding.
    /// </summary>
    private readonly IConditioningModule<T>? _conditioner;

    /// <summary>
    /// The type of control signal this model handles.
    /// </summary>
    private readonly ControlType _controlType;

    /// <summary>
    /// Number of input channels for control signal.
    /// </summary>
    private readonly int _controlChannels;

    /// <summary>
    /// Default conditioning strength.
    /// </summary>
    private double _conditioningStrength = 1.0;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _baseUNet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => CN_LATENT_CHANNELS;



    /// <summary>
    /// Gets the type of control signal this model uses.
    /// </summary>
    public ControlType ControlType => _controlType;

    /// <summary>
    /// Gets or sets the default conditioning strength (0-1).
    /// </summary>
    public double ConditioningStrength
    {
        get => _conditioningStrength;
        set => _conditioningStrength = MathPolyfill.Clamp(value, 0.0, 1.0);
    }

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of ControlNetModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="baseUNet">Optional base U-Net noise predictor.</param>
    /// <param name="vae">Optional custom VAE.</param>
    /// <param name="conditioner">Optional conditioning module for text encoding.</param>
    /// <param name="controlType">The type of control signal.</param>
    /// <param name="additionalControlTypes">
    /// Further control types to hold a ControlNet for, for <see cref="GenerateWithMultiControl"/>. Each is a full
    /// ControlNet with its own weights, as in Multi-ControlNet.
    /// </param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public ControlNetModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? baseUNet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        ControlType controlType = ControlType.Canny,
        ControlType[]? additionalControlTypes = null,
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
            architecture,
            constructionSeed: seed)
    {
        _controlType = controlType;
        _conditioner = conditioner;
        _controlChannels = GetControlChannels(controlType);
        _additionalControlTypes = additionalControlTypes is null
            ? Array.Empty<ControlType>()
            : additionalControlTypes.Where(type => type != controlType).Distinct().ToArray();

        InitializeLayers(baseUNet, vae, seed);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the U-Net, the VAE and the ControlNets.
    /// </summary>
    [MemberNotNull(nameof(_baseUNet), nameof(_vae), nameof(_controlNet), nameof(_additionalControlNets))]
    private void InitializeLayers(UNetNoisePredictor<T>? baseUNet, StandardVAE<T>? vae, int? seed)
    {
        _baseUNet = baseUNet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: CN_LATENT_CHANNELS,
            outputChannels: CN_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 768,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: CN_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);

        // Each ControlNet copies the U-Net's encoder topology, so it takes its sizes from the U-Net it controls.
        _controlNet = new ControlNetBranch<T>(_baseUNet, _controlChannels);
        _additionalControlNets = new Dictionary<ControlType, ControlNetBranch<T>>();
        foreach (var type in _additionalControlTypes)
            _additionalControlNets[type] = new ControlNetBranch<T>(_baseUNet, GetControlChannels(type));
    }

    #endregion

    /// <summary>
    /// Gets the number of input channels for a control type.
    /// </summary>
    internal static int GetControlChannels(ControlType type)
    {
        return type switch
        {
            ControlType.Canny => 1,      // Single channel edge map
            ControlType.Depth => 1,      // Single channel depth
            ControlType.Normal => 3,     // RGB normal map
            ControlType.Pose => 3,       // RGB pose visualization
            ControlType.Segmentation => 3, // RGB segmentation
            ControlType.Scribble => 1,   // Single channel scribble
            ControlType.LineArt => 1,    // Single channel line art
            ControlType.Hed => 1,        // Single channel HED edges
            ControlType.Mlsd => 1,       // Single channel MLSD lines
            _ => 3                       // Default to RGB
        };
    }

    /// <summary>
    /// The ControlNet for <paramref name="controlType"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The model holds no ControlNet for that type.</exception>
    internal ControlNetBranch<T> ControlNetFor(ControlType controlType)
    {
        if (controlType == _controlType) return _controlNet;
        if (_additionalControlNets.TryGetValue(controlType, out var branch)) return branch;
        throw new ArgumentException(
            $"This model holds a ControlNet for {_controlType}" +
            (_additionalControlTypes.Length > 0 ? $" and {string.Join(", ", _additionalControlTypes)}" : string.Empty) +
            $", not {controlType}. Pass the type in additionalControlTypes when constructing the model.",
            nameof(controlType));
    }

    /// <summary>
    /// Generates an image with control signal.
    /// </summary>
    /// <param name="prompt">The text prompt describing the desired image.</param>
    /// <param name="controlImage">The control image (e.g., edge map, depth map).</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output image width.</param>
    /// <param name="height">Output image height.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="conditioningStrength">How strongly to apply the control (0-1).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image tensor.</returns>
    public virtual Tensor<T> GenerateWithControl(
        string prompt,
        Tensor<T> controlImage,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        double? conditioningStrength = null,
        int? seed = null)
    {
        var effectiveStrength = conditioningStrength ?? _conditioningStrength;
        var controls = new[] { (_controlNet, _controlNet.EncodeHint(controlImage), effectiveStrength) };
        return GenerateWithControls(
            prompt, controls, negativePrompt, width, height, numInferenceSteps, guidanceScale, seed);
    }

    /// <summary>
    /// Generates an image with multiple control signals.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImages">Array of control images.</param>
    /// <param name="controlTypes">Array of control types.</param>
    /// <param name="conditioningStrengths">Array of conditioning strengths.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width.</param>
    /// <param name="height">Output height.</param>
    /// <param name="numInferenceSteps">Number of steps.</param>
    /// <param name="guidanceScale">Guidance scale.</param>
    /// <param name="seed">Random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithMultiControl(
        string prompt,
        Tensor<T>[] controlImages,
        ControlType[] controlTypes,
        double[]? conditioningStrengths = null,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        int? seed = null)
    {
        if (controlImages.Length != controlTypes.Length)
        {
            throw new ArgumentException("Number of control images must match number of control types.");
        }

        if (conditioningStrengths != null && conditioningStrengths.Length != controlImages.Length)
        {
            throw new ArgumentException(
                $"Number of conditioning strengths ({conditioningStrengths.Length}) must match number of control images ({controlImages.Length}).");
        }

        // Default strengths to 1.0
        var strengths = conditioningStrengths ?? Enumerable.Repeat(1.0, controlImages.Length).ToArray();

        // One ControlNet per control image; their residuals are summed at every step (Multi-ControlNet).
        var controls = new (ControlNetBranch<T> Branch, Tensor<T> Hint, double Strength)[controlImages.Length];
        for (int i = 0; i < controlImages.Length; i++)
        {
            var branch = ControlNetFor(controlTypes[i]);
            controls[i] = (branch, branch.EncodeHint(controlImages[i]), strengths[i]);
        }

        return GenerateWithControls(
            prompt, controls, negativePrompt, width, height, numInferenceSteps, guidanceScale, seed);
    }

    /// <summary>
    /// Generates an image with the given ControlNets, each with its encoded control image and strength.
    /// </summary>
    private Tensor<T> GenerateWithControls(
        string prompt,
        IReadOnlyList<(ControlNetBranch<T> Branch, Tensor<T> Hint, double Strength)> controls,
        string? negativePrompt,
        int width,
        int height,
        int numInferenceSteps,
        double? guidanceScale,
        int? seed)
    {
        // Get text conditioning
        Tensor<T>? promptEmbedding = null;
        Tensor<T>? negativeEmbedding = null;
        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;

        if (_conditioner != null)
        {
            var promptTokens = _conditioner.Tokenize(prompt);
            promptEmbedding = _conditioner.EncodeText(promptTokens);

            if (effectiveGuidanceScale > 1.0)
            {
                if (!string.IsNullOrEmpty(negativePrompt))
                {
                    var negTokens = _conditioner.Tokenize(negativePrompt ?? string.Empty);
                    negativeEmbedding = _conditioner.EncodeText(negTokens);
                }
                else
                {
                    negativeEmbedding = _conditioner.GetUnconditionalEmbedding(1);
                }
            }
        }

        // Calculate latent dimensions
        var latentHeight = height / CN_VAE_SCALE_FACTOR;
        var latentWidth = width / CN_VAE_SCALE_FACTOR;
        var latentShape = new[] { 1, CN_LATENT_CHANNELS, latentHeight, latentWidth };

        // Initialize noise
        var rng = CreateInferenceRng(seed);
        var latents = SampleNoiseTensor(latentShape, rng);

        // Set up scheduler
        Scheduler.SetTimesteps(numInferenceSteps);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            Tensor<T> noisePrediction;

            if (effectiveGuidanceScale > 1.0 && negativeEmbedding != null && promptEmbedding != null)
            {
                var condPred = PredictWithControl(latents, timestep, promptEmbedding, controls);
                var uncondPred = PredictWithControl(latents, timestep, negativeEmbedding, controls);
                noisePrediction = ApplyGuidance(uncondPred, condPred, effectiveGuidanceScale);
            }
            else
            {
                noisePrediction = PredictWithControl(latents, timestep, promptEmbedding, controls);
            }

            var latentVector = latents.ToVector();
            var noiseVector = noisePrediction.ToVector();
            latentVector = Scheduler.Step(noiseVector, timestep, latentVector, NumOps.Zero);
            latents = new Tensor<T>(latentShape, latentVector);
        }

        return DecodeFromLatent(latents);
    }

    /// <summary>
    /// Predicts noise with the ControlNets' residuals injected into the U-Net (Zhang et al. 2023, section 3.3).
    /// </summary>
    /// <remarks>
    /// Each ControlNet runs its encoder copy on the same noisy latent, timestep and text as the U-Net, with its encoded
    /// control image; its zero-convolution outputs, scaled by its strength, are added to the U-Net's skip connections
    /// and middle-block output. Several ControlNets' residuals are summed.
    /// </remarks>
    private Tensor<T> PredictWithControl(
        Tensor<T> latents,
        int timestep,
        Tensor<T>? conditioning,
        IReadOnlyList<(ControlNetBranch<T> Branch, Tensor<T> Hint, double Strength)> controls)
    {
        List<Tensor<T>>? skips = null;
        Tensor<T>? middle = null;
        foreach (var (branch, hint, strength) in controls)
        {
            var (branchSkips, branchMiddle) = branch.ComputeResiduals(_baseUNet, latents, timestep, conditioning, hint);
            if (Math.Abs(strength - 1.0) > 1e-12)
            {
                for (int i = 0; i < branchSkips.Count; i++) branchSkips[i] = ScaleTensor(branchSkips[i], strength);
                branchMiddle = ScaleTensor(branchMiddle, strength);
            }

            if (skips is null || middle is null)
            {
                skips = branchSkips;
                middle = branchMiddle;
                continue;
            }

            for (int i = 0; i < skips.Count; i++) skips[i] = AddTensors(skips[i], branchSkips[i]);
            middle = AddTensors(middle, branchMiddle);
        }

        return skips is null || middle is null
            ? _baseUNet.PredictNoise(latents, timestep, conditioning)
            : _baseUNet.PredictNoiseWithControlResiduals(latents, timestep, conditioning, skips, middle);
    }

    /// <summary>
    /// Predicts noise for one denoising step with this model's ControlNet and <paramref name="controlImage"/>.
    /// </summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> controlImage, double strength = 1.0)
        => PredictWithControl(
            noisyLatent, timestep, conditioning,
            new[] { (_controlNet, _controlNet.EncodeHint(controlImage), strength) });

    /// <summary>The ControlNet for this model's control type.</summary>
    internal ControlNetBranch<T> PrimaryControlNet => _controlNet;

    /// <summary>
    /// Carries each ControlNet's initialized state to a clone. The weights move through the base clone, but a ControlNet
    /// copies the U-Net's encoder on first use (section 3.2): without the state, a clone of a trained model, whose branch
    /// tensors are shared rather than set, would replace them with the U-Net's on its first use.
    /// </summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        var from = (ControlNetModel<T>)source;
        _controlNet.IsInitialized = from._controlNet.IsInitialized;
        foreach (var type in _additionalControlTypes)
            _additionalControlNets[type].IsInitialized = from._additionalControlNets[type].IsInitialized;
    }

    /// <summary>
    /// Scales a tensor by a scalar value.
    /// </summary>
    private Tensor<T> ScaleTensor(Tensor<T> tensor, double scale)
    {
        return Engine.TensorMultiplyScalar(tensor, NumOps.FromDouble(scale));
    }

    /// <summary>
    /// Adds two tensors element-wise with proper shape handling.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "ControlNet",
            Version = "1.0",
            Description = "Spatial conditioning for diffusion models via trainable encoder copy",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "unet-controlnet");
        m.SetProperty("base_model", "Stable Diffusion 1.5");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("context_dim", 768);
        m.SetProperty("control_type", _controlType.ToString());
        m.SetProperty("conditioning_strength", _conditioningStrength);
        m.SetProperty("latent_channels", CN_LATENT_CHANNELS);
        return m;
    }
}

/// <summary>
/// Types of control signals supported by ControlNet.
/// </summary>
public enum ControlType
{
    /// <summary>Canny edge detection map.</summary>
    Canny,
    /// <summary>Depth map from MiDaS or similar.</summary>
    Depth,
    /// <summary>Surface normal map.</summary>
    Normal,
    /// <summary>OpenPose body keypoints.</summary>
    Pose,
    /// <summary>Semantic segmentation map.</summary>
    Segmentation,
    /// <summary>User-drawn scribbles.</summary>
    Scribble,
    /// <summary>Line art/sketch.</summary>
    LineArt,
    /// <summary>HED (Holistically-Nested Edge Detection).</summary>
    Hed,
    /// <summary>MLSD (Mobile Line Segment Detection).</summary>
    Mlsd,
    /// <summary>SoftEdge detection.</summary>
    SoftEdge,
    /// <summary>Shuffle/random structure.</summary>
    Shuffle,
    /// <summary>Inpaint mask.</summary>
    Inpaint,
    /// <summary>Tile upscaling control for detail preservation.</summary>
    Tile,
    /// <summary>QR code pattern control for embedding QR codes in images.</summary>
    QR,
    /// <summary>Brightness map control for lighting guidance.</summary>
    Brightness,
    /// <summary>Color palette control for color guidance.</summary>
    Color,
    /// <summary>Content shuffle for structure-aware style transfer.</summary>
    ContentShuffle,
    /// <summary>Recolor control for guided recoloring of images.</summary>
    Recolor,
    /// <summary>FaceID control for identity-preserving face generation.</summary>
    FaceID,
    /// <summary>Reference-only control using image features without explicit conditioning.</summary>
    Reference,
    /// <summary>DWPose whole-body keypoint detection (improved over OpenPose).</summary>
    DWPose,
    /// <summary>MediaPipe face mesh landmarks for facial control.</summary>
    MediaPipeFace,
    /// <summary>Inpainting mask for region-specific generation.</summary>
    InpaintMask,
    /// <summary>SAM (Segment Anything Model) segmentation maps.</summary>
    SAMSegment,
    /// <summary>Color palette extraction for palette-guided generation.</summary>
    ColorPalette
}

/// <summary>
/// ControlNet encoder per Zhang et al. (2023) "Adding Conditional Control to Text-to-Image Diffusion Models".
/// Uses convolutional layers (NOT dense/fully-connected) operating on spatial [C, H, W] tensors.
/// Zero convolutions are 1×1 convolutions initialized to zero for safe integration with pretrained models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ControlNetEncoder<T> : IParameterSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _inputChannels;
    private readonly int _baseChannels;
    private readonly int[] _channelMultipliers;
    private readonly int _imageSize;

    // Per the paper: convolutional down blocks + 1×1 zero convolutions
    private readonly List<ConvolutionalLayer<T>> _downBlocks;
    private readonly List<ConvolutionalLayer<T>> _zeroConvs;

    /// <summary>The zero convolutions: the only weights of a fresh encoder that hold values.</summary>
    internal IReadOnlyList<ConvolutionalLayer<T>> ZeroConvolutions => _zeroConvs;

    /// <summary>
    /// Gets the number of parameters in this encoder.
    /// </summary>
    public long ParameterCount { get; private set; }

    /// <summary>
    /// Initializes a new ControlNetEncoder with convolutional layers per the paper.
    /// </summary>
    public ControlNetEncoder(
        int inputChannels,
        int baseChannels,
        int[] channelMultipliers,
        int imageSize = 64,
        int? seed = null)
    {
        // No model builds this encoder any more (the ControlNet models use ControlNetBranch), so it arms its own
        // seed sequence: equal seeds give equal layers whatever the thread built last.
        LayerInitializationSeedScope.ResetForModelConstruction(seed);
        _inputChannels = inputChannels;
        _baseChannels = baseChannels;
        _channelMultipliers = channelMultipliers;
        _imageSize = imageSize;

        _downBlocks = new List<ConvolutionalLayer<T>>();
        _zeroConvs = new List<ConvolutionalLayer<T>>();

        InitializeLayers(seed);
    }

    private void InitializeLayers(int? seed)
    {
        int spatialSize = _imageSize;

        // These convs use the lazy-default ctor (input depth resolved on first
        // forward). Resolve each one's SHAPE ONLY at construction — sets InputDepth
        // (so ParameterCount is exact and matches GetParameters().Length, and so the
        // ZeroInitializeConv sizing below is correct) without allocating the kernel.
        // Channels follow the Encode() data flow: inProj sees the control image
        // (inputChannels), zeroProj sees inProj's output (baseChannels), each
        // downBlock sees the previous block's output (prevChannels), and each zero
        // conv sees its downBlock's output (channels).

        // Input projection: 3×3 conv, inputChannels → baseChannels, same padding
        int padding = 1; // 3×3 kernel with padding=1 preserves spatial size
        var inProj = new ConvolutionalLayer<T>(
            _baseChannels, kernelSize: 3, stride: 1, padding: padding,
            activationFunction: new SiLUActivation<T>());
        inProj.ResolveShapesOnly([1, _inputChannels, spatialSize, spatialSize]);
        _downBlocks.Add(inProj);

        // Zero convolution for input: 1×1 conv initialized to zero (per paper)
        var zeroProj = new ConvolutionalLayer<T>(
            _baseChannels, kernelSize: 1, stride: 1, padding: 0,
            activationFunction: (IActivationFunction<T>?)null);
        zeroProj.ResolveShapesOnly([1, _baseChannels, spatialSize, spatialSize]);
        ZeroInitializeConv(zeroProj);
        _zeroConvs.Add(zeroProj);

        // Down blocks with stride-2 convolution for downsampling
        int prevChannels = _baseChannels;
        foreach (var mult in _channelMultipliers)
        {
            int channels = _baseChannels * mult;

            // Conv output size: floor((input + 2*padding - kernel) / stride) + 1
            int outSpatial = Math.Max(1, (spatialSize + 2 * 1 - 3) / 2 + 1);
            var downBlock = new ConvolutionalLayer<T>(
                channels, kernelSize: 3, stride: 2, padding: 1,
                activationFunction: new SiLUActivation<T>());
            downBlock.ResolveShapesOnly([1, prevChannels, spatialSize, spatialSize]);
            _downBlocks.Add(downBlock);

            spatialSize = outSpatial;

            // Zero convolution: 1×1 conv at this resolution
            var zc = new ConvolutionalLayer<T>(
                channels, kernelSize: 1, stride: 1, padding: 0,
                activationFunction: (IActivationFunction<T>?)null);
            zc.ResolveShapesOnly([1, channels, spatialSize, spatialSize]);
            ZeroInitializeConv(zc);
            _zeroConvs.Add(zc);

            prevChannels = channels;
        }

        // Count parameters. ParameterCount is long, so accumulate in long
        // and skip the per-layer narrowing — the prior `(int)x.ParameterCount`
        // would silently wrap before the long-typed property got the sum,
        // which defeats the whole long-widening goal.
        ParameterCount = 0L;
        foreach (var block in _downBlocks)
            ParameterCount += block.ParameterCount;
        foreach (var zc in _zeroConvs)
            ParameterCount += zc.ParameterCount;
    }

    /// <summary>
    /// Describes the encoder as the one aggregate slot its flat GetParameters/SetParameters carry, with the
    /// readiness its convolutions actually have.
    /// </summary>
    /// <remarks>
    /// The down blocks are shape-resolved but lazy until the first encode, while the zero convolutions are
    /// written at construction. Without this, the owning model's manifest fell back to treating a plain
    /// parameter source as fully materialized, so it claimed ~24 M values (at FLUX's widths) that no layer
    /// held. Copy-on-write Clone then saw "registered parameter surface proves more than the layer state
    /// covers", declined to share, and fell back to copying every weight of the 12 B-parameter
    /// ControlNet-FLUX model -- materializing it twice, which ran past the nightly's 10-minute hang limit
    /// and was reported as a crashed test host (#2447).
    /// </remarks>
    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
    {
        long materialized = 0;
        foreach (var block in _downBlocks) materialized += MaterializedCount(block);
        foreach (var zc in _zeroConvs) materialized += MaterializedCount(zc);

        var readiness = ParameterCount == 0
            ? AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
            : materialized >= ParameterCount
                ? AiDotNet.Models.Parameters.ParameterReadiness.Materialized
                : AiDotNet.Models.Parameters.ParameterReadiness.ShapeResolvedUnmaterialized;
        return new[]
        {
            new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                "$", AiDotNet.Models.Parameters.ParameterSlotRole.Trainable, readiness, ParameterCount,
                materializedParameterCount: System.Math.Min(materialized, ParameterCount))
        };
    }

    private static long MaterializedCount(ConvolutionalLayer<T> layer)
    {
        long count = 0;
        foreach (var slot in layer.GetParameterLayout()) count += slot.MaterializedParameterCount;
        return count;
    }

    /// <summary>
    /// Initializes a convolutional layer's weights and biases to zero (zero convolution per paper).
    /// </summary>
    private static void ZeroInitializeConv(ConvolutionalLayer<T> layer)
    {
        // Vector<T>(int length) zero-fills the backing storage by default — the underlying
        // array allocation initializes every element to default(T), which is the additive
        // identity for every numeric type (0 for float/double/int, etc.). This matches the
        // ControlNet paper's "zero convolution" requirement: zc(x) = 0 at initialization so
        // the residual connection passes through the frozen base model unchanged on step 0.
        var zeroParams = new Vector<T>((int)layer.ParameterCount);
        layer.SetParameters(zeroParams);
    }

    /// <summary>
    /// Encodes a control image into multi-scale features.
    /// Input should be [C, H, W] spatial tensor.
    /// </summary>
    public List<Tensor<T>> Encode(Tensor<T> controlImage)
    {
        var features = new List<Tensor<T>>();
        var x = controlImage;

        for (int i = 0; i < _downBlocks.Count; i++)
        {
            x = _downBlocks[i].Forward(x);
            var feat = _zeroConvs[i].Forward(x);
            features.Add(feat);
        }

        return features;
    }

    /// <summary>
    /// Gets all parameters as a vector.
    /// </summary>
    public Vector<T> GetParameters()
    {
        // ParameterCount describes every shape-resolved convolution, including kernels whose storage
        // is intentionally lazy. A concrete read must cross the lifecycle boundary before capturing
        // the vector; otherwise Count and Get disagree and any containing model slices the following
        // component at the wrong offset (ControlNet++ clone emitted 55,871,135 fewer values).
        foreach (var block in _downBlocks) block.MaterializeParameters();
        foreach (var zc in _zeroConvs) zc.MaterializeParameters();

        // Single-allocation concat — avoids the List<T> + per-element Add + ToArray
        // triple-copy. Vector<T>.Concatenate pre-sizes one result and vectorized-
        // copies each conv's params in once.
        var parts = new List<Vector<T>>(_downBlocks.Count + _zeroConvs.Count);
        foreach (var block in _downBlocks) parts.Add(block.GetParameters());
        foreach (var zc in _zeroConvs) parts.Add(zc.GetParameters());
        return Vector<T>.Concatenate(parts.ToArray());
    }

    /// <summary>
    /// Sets all parameters from a vector.
    /// </summary>
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
        {
            throw new ArgumentException(
                $"Expected {ParameterCount} ControlNet encoder parameters, got {parameters.Length}.",
                nameof(parameters));
        }

        int offset = 0;

        foreach (var block in _downBlocks)
        {
            int count = checked((int)block.ParameterCount);
            block.SetParameters(parameters.GetSubVector(offset, count));
            offset += count;
        }

        foreach (var zc in _zeroConvs)
        {
            int count = checked((int)zc.ParameterCount);
            zc.SetParameters(parameters.GetSubVector(offset, count));
            offset += count;
        }
    }
}
