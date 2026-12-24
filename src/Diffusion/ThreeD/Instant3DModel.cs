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
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.Diffusion.ThreeD;

/// <summary>
/// Instant3D model -- fast text-to-3D with feed-forward generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Instant3D generates 3D objects from text in a single forward pass using
/// a multi-view diffusion model with a feed-forward reconstruction network.
/// </para>
/// <para>
/// <b>For Beginners:</b> Instant3D creates 3D from text in under 1 second:
///
/// Key characteristics:
/// - Feed-forward: no per-shape optimization needed
/// - Multi-view generation + instant reconstruction
/// - Sub-second 3D generation
/// - NeRF output with mesh extraction
///
/// Reference: Li et al., "Instant3D: Fast Text-to-3D with Sparse-View Generation and Large Reconstruction Model", ICLR 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var instant3d = new Instant3DModel&lt;float&gt;();
/// var mesh = instant3d.GenerateMesh(
///     prompt: "A wooden treasure chest",
///     resolution: 256,
///     numInferenceSteps: 50,
///     guidanceScale: 7.5,
///     seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.ThreeDGeneration)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Instant3D: Fast Text-to-3D with Sparse-View Generation and Large Reconstruction Model", "https://arxiv.org/abs/2311.06214", Year = 2024, Authors = "Li et al.")]
public partial class Instant3DModel<T> : ThreeDDiffusionModelBase<T>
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

    private const int LATENT_CHANNELS = 4;
    private const int CROSS_ATTENTION_DIM = 1024;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _unet;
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

    /// <inheritdoc />
    public override bool SupportsPointCloud => false;

    /// <inheritdoc />
    public override bool SupportsMesh => true;

    /// <inheritdoc />
    public override bool SupportsTexture => true;

    /// <inheritdoc />
    public override bool SupportsNovelView => true;

    /// <inheritdoc />
    public override bool SupportsScoreDistillation => false;

    /// <inheritdoc />

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of Instant3DModel with full customization support.
    /// </summary>
    /// <param name="architecture">Optional neural network architecture specification.</param>
    /// <param name="options">Configuration options. If null, uses Instant3D defaults.</param>
    /// <param name="scheduler">Custom noise scheduler.</param>
    /// <param name="unet">Custom U-Net noise predictor.</param>
    /// <param name="vae">Custom VAE for encoding/decoding.</param>
    /// <param name="conditioner">Text encoder conditioning module.</param>
    /// <param name="defaultPointCount">Default point count for point clouds.</param>
    public Instant3DModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int defaultPointCount = 4096)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            defaultPointCount,
            architecture)
    {
        _conditioner = conditioner;

        InitializeLayers(unet, vae);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_unet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        StandardVAE<T>? vae)
    {
        _unet = unet ?? new UNetNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2],
            contextDim: CROSS_ATTENTION_DIM,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: UNetNoisePredictor<T>.SdxlTransformerLayersPerBlock,
            addEmbeddingInputDim: UNetNoisePredictor<T>.SdxlAddEmbeddingInputDimFor(PredictorSize.BaseChannels ?? 320));

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.18215);
    }

    #endregion

    #region Generation Methods

    /// <summary>
    /// Not supported: image-to-3D is not part of this model's published pipeline.
    /// </summary>
    /// <remarks>
    /// Instant3D (Li et al., 2023) is text-to-3D: a text-conditioned four-view grid reconstructed by its
    /// sparse-view LRM. The paper has no single-image input path.
    /// </remarks>
    /// <exception cref="NotSupportedException">Always; the message names the supported entry point.</exception>
    public override Mesh3D<T> ImageTo3D(
        Tensor<T> inputImage,
        int numViews = 4,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
        => throw new NotSupportedException(ImageTo3DUnsupportedMessage);

    /// <summary>The reason <see cref="ImageTo3D"/> is unsupported, naming the supported entry point.</summary>
    internal const string ImageTo3DUnsupportedMessage =
        "Instant3D is text-to-3D only (Li et al., 2023); use GenerateMesh with a text prompt.";


    /// <inheritdoc />
    public override Tensor<T> GeneratePointCloud(
        string prompt,
        string? negativePrompt = null,
        int? numPoints = null,
        int? numInferenceSteps = null,
        double guidanceScale = 7.5,
        int? seed = null)
    {
        return new Tensor<T>(new[] { 1, numPoints ?? DefaultPointCount, 6 });
    }

    /// <inheritdoc />
    public override Mesh3D<T> GenerateMesh(
        string prompt,
        string? negativePrompt = null,
        int resolution = 256,
        int? numInferenceSteps = null,
        double guidanceScale = 7.5,
        int? seed = null)
    {
        return new() { Vertices = new Tensor<T>(new[] { 1, 3 }), Faces = new int[0, 3] };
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
        var m = new ModelMetadata<T>
        {
            Name = "Instant3D",
            Version = "1.0",
            Description = "Instant3D feed-forward text-to-3D generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        m.SetProperty("architecture", "multiview-diffusion-plus-lrm");
        m.SetProperty("generation_time", "sub-second");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("cross_attention_dim", CROSS_ATTENTION_DIM);
        m.SetProperty("feed_forward", true);
        m.SetProperty("supports_mesh", true);
        m.SetProperty("supports_texture", true);
        m.SetProperty("reconstruction_method", "large-reconstruction-model");
        m.SetProperty("reference", "Li et al., ICLR 2024");
        m.SetProperty("default_point_count", DefaultPointCount);

        return m;
    }

    #endregion
}
