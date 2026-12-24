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

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// Imagen 2 model for improved cascaded text-to-image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>Not verified:</b> Imagen 2 is a closed product and its network is not published.
/// This class is a generic U-Net with an image VAE with sizes chosen in this library,
/// so it does not reproduce the product.
/// </para>
/// <para>
/// Imagen 2 is Google DeepMind's improved text-to-image model, successor to the original Imagen.
/// It features improved image quality, better text rendering, and enhanced prompt following.
/// </para>
/// <para>
/// <b>For Beginners:</b> Imagen 2 is Google's upgraded image generator:
///
/// Key improvements over Imagen 1:
/// - Much better text rendering in images
/// - Improved photorealism and detail
/// - Better safety filtering
/// - Enhanced prompt following
///
/// How Imagen 2 works:
/// 1. Text encoder produces rich embeddings
/// 2. Base model generates low-resolution image (64x64)
/// 3. Cascaded super-resolution: 64 -> 256 -> 1024
/// 4. Each stage uses U-Net with cross-attention to text
///
/// Use Imagen 2 when you need:
/// - Photorealistic image generation
/// - Text rendered correctly in images
/// - High fidelity to complex prompts
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Cascaded latent diffusion with Efficient U-Net
/// - Base model: 64x64 generation
/// - Super-resolution stages: 64->256, 256->1024
/// - Text encoder: T5-XXL (frozen, 4096-dim)
/// - Dynamic thresholding for high guidance scales
///
/// Reference: Google DeepMind, "Imagen 2", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 50 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 8, 8 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new Imagen2Model&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Imagen 2", "https://deepmind.google/technologies/imagen-2/")]
public partial class Imagen2Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    public const int DefaultWidth = 1024;
    public const int DefaultHeight = 1024;
    private const int LATENT_CHANNELS = 4;
    private const int CROSS_ATTENTION_DIM = 4096;
    private const double DEFAULT_GUIDANCE_SCALE = 7.5;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly bool _isImagen3;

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

    /// <summary>
    /// Counts the flat-API parameter surface (predictor + VAE). The
    /// trainable <c>_conditioner</c> is intentionally excluded here
    /// because <see cref="GetParameters"/> / <see cref="SetParameters"/>
    /// move only that surface — flat <see cref="Vector{T}"/> is
    /// int-bounded and a foundation-scale text encoder would push the
    /// round-trip past <see cref="int.MaxValue"/>. Callers that need
    /// the full count (including conditioner) walk
    /// <see cref="LatentDiffusionModelBase{T}.GetParameterChunks"/>,
    /// which streams predictor + VAE + conditioner per-tensor and
    /// accumulates length in <see cref="long"/>.
    /// </summary>

    /// <summary>
    /// Gets whether this is the Imagen 3 variant.
    /// </summary>
    public bool IsImagen3 => _isImagen3;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of Imagen2Model with full customization support.
    /// </summary>
    /// <param name="options">Configuration options. If null, uses Imagen 2 defaults.</param>
    /// <param name="scheduler">Custom noise scheduler.</param>
    /// <param name="unet">Custom U-Net noise predictor.</param>
    /// <param name="vae">Custom VAE.</param>
    /// <param name="conditioner">Text encoder conditioning module.</param>
    /// <param name="isImagen3">Whether to use Imagen 3 configuration (default: false).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public Imagen2Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        bool isImagen3 = false,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
            },
            scheduler ?? new DDPMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
            architecture)
    {
        _conditioner = conditioner;
        _isImagen3 = isImagen3;
        InitializeLayers(unet, vae, seed);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_unet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        StandardVAE<T>? vae,
        int? seed)
    {
        int baseChannels = _isImagen3 ? 384 : 320;
        int contextDim = _isImagen3 ? 4096 : CROSS_ATTENTION_DIM;

        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? baseChannels,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 3,
            attentionResolutions: [4, 2, 1],
            contextDim: contextDim,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.18215,
            seed: seed);
    }

    #endregion

    #region Generation Methods

    /// <inheritdoc />
    /// <remarks>No published source was found for this number.</remarks>
    protected override int PublishedInferenceSteps => 50;

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        return base.GenerateFromText(
            prompt, negativePrompt, width, height,
            numInferenceSteps, guidanceScale ?? DEFAULT_GUIDANCE_SCALE, seed);
    }

    #endregion

    #region IParameterizable



    #endregion

    #region ICloneable

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var name = _isImagen3 ? "Imagen 3" : "Imagen 2";
        var metadata = new ModelMetadata<T>
        {
            Name = name,
            Version = _isImagen3 ? "3.0" : "2.0",
            Description = $"{name} cascaded text-to-image generation with T5-XXL text encoding",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "cascaded-latent-diffusion");
        metadata.SetProperty("base_model", "Imagen 2");
        metadata.SetProperty("text_encoder", "T5-XXL");
        metadata.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("is_imagen3", _isImagen3);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion

    #region Factory Methods

    /// <summary>
    /// Creates an Imagen 3 model instance.
    /// </summary>
    public static Imagen2Model<T> CreateImagen3(int? seed = null)
    {
        return new Imagen2Model<T>(isImagen3: true, seed: seed);
    }

    #endregion
}
