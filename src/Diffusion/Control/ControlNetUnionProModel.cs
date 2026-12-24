using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks.Layers;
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
/// ControlNet Union Pro model that supports multiple control types in a single model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ControlNet Union Pro consolidates multiple control types into a single unified model,
/// eliminating the need to load separate ControlNet checkpoints for each control type.
/// Supports switching between and combining control modes at inference time.
/// </para>
/// <para>
/// <b>For Beginners:</b> Instead of needing a different model file for edges, depth,
/// poses, etc., this single model handles all control types. You just tell it which
/// type of control image you're providing, and it adapts automatically.
/// </para>
/// <para>
/// Control path: one ControlNet (Zhang et al. 2023) serves every control type, as in ControlNet-Union. A trainable copy
/// of the U-Net's encoder and middle block reads the noisy latent, timestep and text plus the encoded control image, and
/// its zero-convolution outputs are added to the U-Net's skip connections and middle block. The control type enters
/// through a learned embedding of the multi-hot vector of active types, added to the copy's time embedding
/// (control_add_embedding); several conditions are fused by summing their encoded images under one multi-hot vector.
/// The zero convolutions start at zero, so an untrained ControlNet leaves the base prediction unchanged.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a unified ControlNet that handles multiple control types
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 4,
///     DefaultInferenceSteps = 25
/// };
///
/// // Generate with any control type using the same model
/// var controlInput = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 512, 512 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNetUnionProModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(controlInput);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ControlNet++: Improving Conditional Controls with Efficient Consistency Feedback", "https://arxiv.org/abs/2404.07987")]
public partial class ControlNetUnionProModel<T> : LatentDiffusionModelBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_baseUNet);
        RegisterParameterComponent(_controlNet);
        RegisterParameterComponent(_controlTypeEmbedding);
    }

    private const int LATENT_CHANNELS = 4;

    /// <summary>The VAE's spatial downsampling: the control image is this many times the latent's size.</summary>
    private const int CONTROL_VAE_SCALE_FACTOR = 8;
    private const double DEFAULT_GUIDANCE = 7.5;

    private UNetNoisePredictor<T> _baseUNet;
    private StandardVAE<T> _vae;
    /// <summary>
    /// The one ControlNet every control type shares: a trainable copy of the U-Net's encoder and middle block with zero
    /// convolutions into the U-Net's skips and middle block (Zhang et al. 2023).
    /// </summary>
    private ControlNetBranch<T> _controlNet;

    /// <summary>
    /// The control-type embedding (ControlNet-Union's <c>control_add_embedding</c>): maps the multi-hot vector of the
    /// active control types to an embedding added to the ControlNet's time embedding.
    /// </summary>
    private DenseLayer<T> _controlTypeEmbedding;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly ControlType[] _supportedTypes;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _baseUNet;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;


    /// <summary>
    /// Initializes a new ControlNet Union Pro model.
    /// </summary>
    public ControlNetUnionProModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? baseUNet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        ControlType[]? supportedTypes = null,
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
        _supportedTypes = supportedTypes ?? new[]
        {
            ControlType.Canny, ControlType.Depth, ControlType.Pose,
            ControlType.Normal, ControlType.Segmentation, ControlType.LineArt,
            ControlType.SoftEdge, ControlType.Scribble, ControlType.Tile
        };
        InitializeLayers(baseUNet, vae, seed);
    }

    [MemberNotNull(nameof(_baseUNet), nameof(_vae), nameof(_controlNet), nameof(_controlTypeEmbedding))]
    private void InitializeLayers(UNetNoisePredictor<T>? baseUNet, StandardVAE<T>? vae, int? seed)
    {
        _baseUNet = baseUNet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 768,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);

        // One ControlNet for every control type; control images are RGB renderings of their condition.
        _controlNet = new ControlNetBranch<T>(_baseUNet, hintChannels: 3);
        _controlTypeEmbedding = new DenseLayer<T>(
            _baseUNet.TimeEmbeddingDim, (IActivationFunction<T>?)null, InitializationStrategies<T>.Lazy);
        _controlTypeEmbedding.ResolveShapesOnly(new[] { _supportedTypes.Length });
    }

    /// <summary>The shared ControlNet.</summary>
    internal ControlNetBranch<T> ControlNet => _controlNet;

    /// <summary>
    /// Generates an image whose structure follows <paramref name="controlImage"/>, a condition of
    /// <paramref name="controlType"/>.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImage">The control image as an RGB rendering of its condition, [1, 3, height, width].</param>
    /// <param name="controlType">The condition's type; one of the types the model supports.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width in pixels.</param>
    /// <param name="height">Output height in pixels.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default.</param>
    /// <param name="conditioningStrength">How strongly the control acts (the scale of its residuals; 0 turns it off).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithControl(
        string prompt,
        Tensor<T> controlImage,
        ControlType controlType,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
        => GenerateWithMultiControl(
            prompt, new[] { controlImage }, new[] { controlType }, negativePrompt, width, height, InferenceSteps(numInferenceSteps),
            guidanceScale, conditioningStrength, seed);

    /// <summary>
    /// Generates an image following several conditions at once, fused into the one ControlNet: their encoded images are
    /// summed and the control-type embedding marks every active type.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImages">The control images, each [1, 3, height, width].</param>
    /// <param name="controlTypes">The type of each control image; each one of the types the model supports.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width in pixels.</param>
    /// <param name="height">Output height in pixels.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default.</param>
    /// <param name="conditioningStrength">How strongly the control acts (the scale of its residuals; 0 turns it off).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithMultiControl(
        string prompt,
        Tensor<T>[] controlImages,
        ControlType[] controlTypes,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
    {
        var (hint, typeEmbedding) = EncodeControls(controlImages, controlTypes);
        return SampleWithNoisePrediction(
            prompt, negativePrompt,
            new[] { 1, LATENT_CHANNELS, height / CONTROL_VAE_SCALE_FACTOR, width / CONTROL_VAE_SCALE_FACTOR },
            InferenceSteps(numInferenceSteps), guidanceScale, seed,
            (latents, timestep, conditioning) => _controlNet.PredictNoise(
                _baseUNet, latents, timestep, conditioning, hint, conditioningStrength, typeEmbedding));
    }

    /// <summary>Predicts noise for one denoising step with the ControlNet reading the given conditions.</summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T>[] controlImages, ControlType[] controlTypes,
        double strength = 1.0)
    {
        var (hint, typeEmbedding) = EncodeControls(controlImages, controlTypes);
        return _controlNet.PredictNoise(_baseUNet, noisyLatent, timestep, conditioning, hint, strength, typeEmbedding);
    }

    /// <summary>
    /// Encodes the conditions: the sum of the encoded control images, and the control-type embedding of the multi-hot
    /// vector of their types.
    /// </summary>
    private (Tensor<T> Hint, Tensor<T> TypeEmbedding) EncodeControls(Tensor<T>[] controlImages, ControlType[] controlTypes)
    {
        if (controlImages is null) throw new ArgumentNullException(nameof(controlImages));
        if (controlTypes is null) throw new ArgumentNullException(nameof(controlTypes));
        if (controlImages.Length == 0 || controlImages.Length != controlTypes.Length)
            throw new ArgumentException("Give one control type for each control image, and at least one image.", nameof(controlTypes));

        var active = new T[_supportedTypes.Length];
        Tensor<T>? hint = null;
        for (int i = 0; i < controlImages.Length; i++)
        {
            int index = Array.IndexOf(_supportedTypes, controlTypes[i]);
            if (index < 0)
                throw new ArgumentException(
                    $"The model supports {string.Join(", ", _supportedTypes)}; not {controlTypes[i]}.", nameof(controlTypes));
            active[index] = NumOps.One;
            var encoded = _controlNet.EncodeHint(controlImages[i]);
            hint = hint is null ? encoded : Engine.TensorAdd(hint, encoded);
        }

        var typeVector = new Tensor<T>(new[] { 1, _supportedTypes.Length }, new Vector<T>(active));
        var embedding = ControlResiduals.InInferenceMode(
            new ILayer<T>[] { _controlTypeEmbedding }, () => _controlTypeEmbedding.Forward(typeVector));
        return (hint!, embedding);
    }

    /// <summary>
    /// Carries the ControlNet's initialized state to a clone: the weights move through the base clone, but the copy is
    /// taken from the base on first use, and a clone of a trained model must not replace its weights with the base's.
    /// </summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => _controlNet.IsInitialized = ((ControlNetUnionProModel<T>)source)._controlNet.IsInitialized;


    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet-Union-Pro",
            Version = "1.0",
            Description = "Unified ControlNet supporting multiple control types in a single model",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "unet-multi-type-controlnet");
        metadata.SetProperty("base_model", "Stable Diffusion 1.5");
        metadata.SetProperty("text_encoder", "CLIP ViT-L/14");
        metadata.SetProperty("context_dim", 768);
        metadata.SetProperty("supported_types", string.Join(", ", _supportedTypes.Select(t => t.ToString())));
        metadata.SetProperty("num_types", _supportedTypes.Length);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", DEFAULT_GUIDANCE);

        return metadata;
    }
}
