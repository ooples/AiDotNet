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
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// Stable Cascade (Würstchen v3) model for high-resolution text-to-image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Stable Cascade is a three-stage cascaded latent diffusion model developed by Stability AI,
/// based on the Würstchen architecture. It achieves extreme compression (42:1 spatial ratio)
/// allowing fast, high-quality 1024x1024 generation with lower compute requirements.
/// </para>
/// <para>
/// <b>For Beginners:</b> Stable Cascade generates images in three stages, like a relay race:
///
/// How Stable Cascade works:
/// 1. Stage C (Prior): Generates a tiny 24x24 latent from your text prompt (the requested size / 42.67)
/// 2. Stage B (Decoder): Generates the Stage A latent (the requested size / the VAE's downsample factor, 128x128
///    for 1024x1024 with the default 8x VAE), conditioned on the Stage C latent resized to that grid
/// 3. Stage A (VAE): Decodes the Stage B latent to the full 1024x1024 image
///
/// Key characteristics:
/// - Three-stage cascade: Stage C (prior) → Stage B (decoder) → Stage A (VQGAN)
/// - Extreme compression: 42:1 spatial ratio (vs 8:1 for SD 1.5)
/// - Stage C operates in a very small 24×24 latent space (16 channels)
/// - Stage B: ~700M parameters, denoising diffusion
/// - Stage A: VQGAN decoder (frozen, non-diffusion)
/// - Text encoder: CLIP ViT-G/14 (1280-dim embeddings)
/// - Native resolution: 1024x1024
///
/// Advantages over Stable Diffusion:
/// - Much faster training and inference due to extreme compression
/// - Lower VRAM requirements for training
/// - Native 1024x1024 without quality degradation
/// - Better text-image alignment
///
/// Limitations:
/// - Smaller community ecosystem than SD 1.5/SDXL
/// - Three-stage pipeline is more complex to customize
/// - Fewer fine-tuned models available
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Three-stage cascaded latent diffusion
/// - Stage C: Würstchen prior, 1B parameters, 16-channel 24×24 latent
/// - Stage B: Würstchen decoder, ~700M parameters, 4-channel latent at image size / VAE downsample factor
///   (128×128 at 1024×1024 with the default 8x VAE; the paper's 4x VQGAN gives 256×256)
/// - Stage A: VQGAN (EfficientNet-based), frozen during training
/// - Text encoder: CLIP ViT-G/14 (1280-dim, 77 max tokens)
/// - Compression ratio: 42:1 spatial (1024→24)
/// - Noise schedule: Linear beta, 1000 training timesteps
/// - Prediction type: Epsilon prediction
///
/// Reference: Pernias et al., "Würstchen: An Efficient Architecture for Large-Scale Text-to-Image Diffusion Models", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create with industry-standard defaults
/// var cascade = new StableCascadeModel&lt;float&gt;();
///
/// // Generate a 1024x1024 image from text
/// var image = cascade.GenerateFromText(
///     prompt: "A majestic castle on a cliff overlooking the sea",
///     negativePrompt: "blurry, low quality",
///     width: 1024,
///     height: 1024,
///     numInferenceSteps: 30,
///     guidanceScale: 4.0,
///     seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Wuerstchen: An Efficient Architecture for Large-Scale Text-to-Image Diffusion Models", "https://arxiv.org/abs/2306.00637", Year = 2023, Authors = "Pernias et al.")]
public partial class StableCascadeModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_priorUnet);
        RegisterParameterComponent(_decoderUnet);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>
    /// Default image width for Stable Cascade generation.
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for Stable Cascade generation.
    /// </summary>
    public const int DefaultHeight = 1024;

    // stabilityai/stable-cascade-prior prior/config.json: in_channels = out_channels = 16 (diffusers StableCascadeUNet;
    // StableCascadePriorPipeline samples [batch, 16, ceil(h / 42.67), ceil(w / 42.67)]); the decoder reads it as
    // effnet_in_channels 16 (stabilityai/stable-cascade decoder/config.json).
    private const int CASCADE_LATENT_CHANNELS = 16;
    private const int CASCADE_STAGE_B_LATENT_CHANNELS = 4;

    // Earlier versions sampled a 24-channel Stage C; DecodeFromLatent names that layout rather than handing it to the VAE.
    private const int LEGACY_CASCADE_LATENT_CHANNELS = 24;

    /// <summary>
    /// Denoising steps of the Stage B decoder (diffusers' <c>StableCascadeDecoderPipeline</c> default).
    /// </summary>
    private const int CASCADE_STAGE_B_STEPS = 10;
    private const int CASCADE_VAE_SCALE_FACTOR = 42;

    /// <summary>
    /// Pixels per Stage C latent cell: diffusers' <c>StableCascadePriorPipeline</c> <c>resolution_multiple</c>
    /// (42.67), whose Stage C grid is <c>ceil(height / 42.67)</c> by <c>ceil(width / 42.67)</c> (24x24 at 1024).
    /// </summary>
    private const double CASCADE_RESOLUTION_MULTIPLE = 42.67;

    /// <summary>
    /// Cross-attention dimension matching CLIP ViT-G/14 output (1280).
    /// </summary>
    private const int CASCADE_CROSS_ATTENTION_DIM = 1280;

    /// <summary>
    /// Default guidance scale for Stable Cascade (4.0, lower than SD due to better alignment).
    /// </summary>
    private const double CASCADE_DEFAULT_GUIDANCE_SCALE = 4.0;

    #endregion

    #region Fields

    private UNetNoisePredictor<T> _priorUnet;
    private UNetNoisePredictor<T> _decoderUnet;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    /// <summary>
    /// The pixel size the running <see cref="GenerateFromText"/> call asked for, read by
    /// <see cref="DecodeFromLatent"/> to size the Stage B grid; null outside such a call.
    /// </summary>
    private (int Height, int Width)? _requestedImageSize;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _priorUnet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => CASCADE_LATENT_CHANNELS;

    /// <inheritdoc />
    private protected override bool AllowsImageLatentChannelAdaptation => true;

    /// <inheritdoc />

    /// <summary>
    /// Gets the Stage B decoder noise predictor.
    /// </summary>
    public INoisePredictor<T> DecoderNoisePredictor => _decoderUnet;

    /// <summary>
    /// Gets the cross-attention dimension (1280 for CLIP ViT-G/14).
    /// </summary>
    public int CrossAttentionDim => CASCADE_CROSS_ATTENTION_DIM;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of StableCascadeModel with full customization support.
    /// </summary>
    /// <param name="options">
    /// Configuration options. If null, uses Stable Cascade defaults: linear beta [0.0001, 0.02], 1000 timesteps.
    /// </param>
    /// <param name="scheduler">
    /// Custom noise scheduler. If null, creates a DDIM scheduler with Stable Cascade settings.
    /// </param>
    /// <param name="priorUnet">
    /// Custom Stage C prior U-Net. If null, creates the standard ~1B parameter prior.
    /// </param>
    /// <param name="decoderUnet">
    /// Custom Stage B decoder U-Net. If null, creates the standard ~700M parameter decoder.
    /// It takes 20 input channels (the 4-channel Stage B latent with the 16-channel Stage C latent concatenated)
    /// and predicts 4.
    /// </param>
    /// <param name="vae">
    /// Custom Stage A VQGAN/VAE. If null, creates the standard Stable Cascade VQGAN.
    /// </param>
    /// <param name="conditioner">
    /// Text encoder conditioning module (typically CLIP ViT-G/14).
    /// </param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public StableCascadeModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? priorUnet = null,
        UNetNoisePredictor<T>? decoderUnet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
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
        _conditioner = conditioner;

        InitializeLayers(priorUnet, decoderUnet, vae, seed);

        SetGuidanceScale(CASCADE_DEFAULT_GUIDANCE_SCALE);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the Stage C prior, Stage B decoder, and Stage A VQGAN layers,
    /// using custom layers from the user if provided or creating industry-standard
    /// layers from the Würstchen paper.
    /// </summary>
    [MemberNotNull(nameof(_priorUnet), nameof(_decoderUnet), nameof(_vae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? priorUnet,
        UNetNoisePredictor<T>? decoderUnet,
        StandardVAE<T>? vae,
        int? seed)
    {
        // Stage A: VAE decoder (frozen during training). Built first: its downsample factor sets the Stage B grid.
        // Decodes the 4-channel Stage B latent (1024 / 8 = 128x128 by default) to the 1024x1024 image.
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: CASCADE_STAGE_B_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 0.3611,
            seed: seed);

        // Stage C: Prior U-Net (~1B parameters)
        // Generates the 16-channel Stage C latent from text conditioning, 24x24 at 1024x1024.
        _priorUnet = priorUnet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: CASCADE_LATENT_CHANNELS,
            outputChannels: CASCADE_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 384,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 3,
            attentionResolutions: [4, 2, 1],
            contextDim: CASCADE_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            inputHeight: StageCGridSize(DefaultHeight));

        // Stage B: Decoder U-Net (~700M parameters)
        // Denoises the 4-channel Stage B latent on the Stage B grid (DefaultHeight / VAE downsample factor),
        // conditioned on the Stage C latent resized to that grid and concatenated to its input channels
        // (4 + 16 in, 4 out).
        _decoderUnet = decoderUnet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: CASCADE_STAGE_B_LATENT_CHANNELS + CASCADE_LATENT_CHANNELS,
            outputChannels: CASCADE_STAGE_B_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [4, 2, 1],
            contextDim: CASCADE_CROSS_ATTENTION_DIM,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            inputHeight: DefaultHeight / _vae.DownsampleFactor);
    }

    #endregion

    #region Generation Methods

    // The prior's steps on the published model card; stage B has its own ten.
    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 20;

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
        var effectiveGuidanceScale = guidanceScale ?? CASCADE_DEFAULT_GUIDANCE_SCALE;
        ValidateImageSize(height, width);

        // The base samples the Stage C latent on a grid of (size / VAE.DownsampleFactor); asking it for the Stage C
        // grid times that factor makes it the paper's ceil(size / 42.67) grid. Stage B then decodes to the
        // requested size.
        int factor = VAE.DownsampleFactor;
        var previous = _requestedImageSize;
        _requestedImageSize = (height, width);
        try
        {
            return base.GenerateFromText(
                prompt,
                negativePrompt,
                StageCGridSize(width) * factor,
                StageCGridSize(height) * factor,
                numInferenceSteps,
                effectiveGuidanceScale,
                seed);
        }
        finally
        {
            _requestedImageSize = previous;
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// A pixel shape [batch, channels, height, width] samples the Stage C latent on the
    /// <c>ceil(size / 42.67)</c> grid and decodes it through Stage B and the VAE to [batch, 3, height, width]; a
    /// Stage C latent shape returns the Stage C latent.
    /// </remarks>
    public override Tensor<T> Generate(int[] shape, int? numInferenceSteps = null, int? seed = null)
    {
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (shape.Length < 4 || shape[1] == CASCADE_LATENT_CHANNELS)
            return base.Generate(shape, numInferenceSteps, seed);

        ValidateImageSize(shape[2], shape[3]);
        var prior = base.Generate(StageCShape(shape), numInferenceSteps, seed);
        return AiDotNet.Helpers.NanToNumHelper.Apply(Engine, DecodeCascade(prior, shape[2], shape[3]), 0.0, 0.0, 0.0);
    }

    /// <inheritdoc />
    /// <remarks>The asynchronous form of <see cref="Generate(int[], int?, int?)"/>, with the same shapes.</remarks>
    public override async System.Threading.Tasks.ValueTask<Tensor<T>> GenerateAsync(
        int[] shape,
        int? numInferenceSteps = null,
        int? seed = null,
        System.Threading.CancellationToken cancellationToken = default)
    {
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (shape.Length < 4 || shape[1] == CASCADE_LATENT_CHANNELS)
            return await base.GenerateAsync(shape, numInferenceSteps, seed, cancellationToken).ConfigureAwait(false);

        ValidateImageSize(shape[2], shape[3]);
        var prior = await base.GenerateAsync(StageCShape(shape), numInferenceSteps, seed, cancellationToken)
            .ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        return AiDotNet.Helpers.NanToNumHelper.Apply(Engine, DecodeCascade(prior, shape[2], shape[3]), 0.0, 0.0, 0.0);
    }

    /// <inheritdoc />
    public override Tensor<T> ImageToImage(
        Tensor<T> inputImage,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.75,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var effectiveGuidanceScale = guidanceScale ?? CASCADE_DEFAULT_GUIDANCE_SCALE;

        return base.ImageToImage(
            inputImage,
            prompt,
            negativePrompt,
            strength,
            numInferenceSteps,
            effectiveGuidanceScale,
            seed);
    }

    /// <summary>
    /// Decodes a latent to pixels through the cascade: a Stage C latent (16 channels) first runs through the
    /// Stage B decoder, whose 4-channel latent the Stage A VAE decodes; a Stage B latent (4 channels) goes to
    /// the VAE directly.
    /// </summary>
    /// <param name="latent">A Stage C latent [batch, 16, h, w] or a Stage B latent [batch, 4, h, w].</param>
    /// <exception cref="ArgumentException">
    /// A [batch, 24, h, w] latent: earlier versions' 24-channel Stage C, which the 16-channel prior no longer produces.
    /// </exception>
    /// <returns>The decoded image.</returns>
    /// <remarks>
    /// The image size is the one the running <see cref="GenerateFromText"/> call asked for; otherwise it is the
    /// Stage C grid times 42.67 (1024x1024 for a 24x24 Stage C latent), rounded down to a multiple of the VAE's
    /// downsample factor. Stage B samples a [batch, 4, height / f, width / f] latent (f the VAE's downsample
    /// factor) from noise with the model's scheduler (<c>CASCADE_STAGE_B_STEPS</c> steps, as diffusers'
    /// <c>StableCascadeDecoderPipeline</c>), the decoder U-Net reading the Stage C latent resized to that grid
    /// (bilinear, corners aligned, as the official Stage B) concatenated to its input. The Stage B noise is seeded
    /// from the Stage C latent itself, so a seeded generation stays reproducible on every generation path.
    /// </remarks>
    public override Tensor<T> DecodeFromLatent(Tensor<T> latent)
    {
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        bool unbatchedStageC = latent.Rank == 3 && latent.Shape[0] == CASCADE_LATENT_CHANNELS;
        bool unbatchedLegacy = latent.Rank == 3 && latent.Shape[0] == LEGACY_CASCADE_LATENT_CHANNELS;
        if ((latent.Rank == 4 && latent.Shape[1] == LEGACY_CASCADE_LATENT_CHANNELS) || unbatchedLegacy)
        {
            throw new ArgumentException(
                $"A {LEGACY_CASCADE_LATENT_CHANNELS}-channel latent is the Stage C layout of earlier versions; Stage C is "
                + $"{CASCADE_LATENT_CHANNELS} channels, as stabilityai/stable-cascade-prior. Regenerate the latent with "
                + "this version, or pass a 4-channel Stage B latent.",
                nameof(latent));
        }

        if (unbatchedStageC)
        {
            var batched = Engine.Reshape(latent, new[] { 1, latent.Shape[0], latent.Shape[1], latent.Shape[2] });
            var (h, w) = _requestedImageSize ?? (
                ImageSizeForStageCGrid(batched.Shape[2]), ImageSizeForStageCGrid(batched.Shape[3]));
            var decodedBatched = DecodeCascade(batched, h, w);
            return Engine.Reshape(decodedBatched, new[] { decodedBatched.Shape[1], decodedBatched.Shape[2], decodedBatched.Shape[3] });
        }

        if (latent.Rank != 4 || latent.Shape[1] != CASCADE_LATENT_CHANNELS)
            return base.DecodeFromLatent(latent);

        var (height, width) = _requestedImageSize ?? (
            ImageSizeForStageCGrid(latent.Shape[2]), ImageSizeForStageCGrid(latent.Shape[3]));
        return DecodeCascade(latent, height, width);
    }

    /// <summary>
    /// Runs Stage B for a Stage C latent and decodes its latent with the VAE to a [batch, 3, height, width] image.
    /// </summary>
    private Tensor<T> DecodeCascade(Tensor<T> prior, int height, int width)
    {
        int factor = VAE.DownsampleFactor;
        int gridHeight = height / factor;
        int gridWidth = width / factor;
        if (gridHeight < 1 || gridWidth < 1)
            throw new ArgumentException(
                $"An image of {height}x{width} is smaller than one cell of the VAE's {factor}x downsampling.");

        var conditioning = StageBConditioning(prior, gridHeight, gridWidth);
        int[] stageBShape = { prior.Shape[0], CASCADE_STAGE_B_LATENT_CHANNELS, gridHeight, gridWidth };
        var stageB = GenerateConditioned(stageBShape, CASCADE_STAGE_B_STEPS, StageBSeed(prior), standardNoise: null,
            (sample, timestep) => _decoderUnet.PredictNoise(
                Engine.TensorConcatenate(new[] { sample, conditioning }, axis: 1), timestep, null));
        return base.DecodeFromLatent(stageB);
    }

    /// <summary>
    /// The Stage C latent resized to the Stage B grid, as the official Stable Cascade Stage B
    /// (Stability-AI/StableCascade <c>modules/stage_b.py</c>:
    /// <c>nn.functional.interpolate(effnet, size=x.shape[-2:], mode='bilinear', align_corners=True)</c>).
    /// </summary>
    internal Tensor<T> StageBConditioning(Tensor<T> prior, int gridHeight, int gridWidth)
    {
        if (prior.Shape[2] == gridHeight && prior.Shape[3] == gridWidth)
            return prior;
        return Engine.Interpolate(prior, new[] { gridHeight, gridWidth }, InterpolateMode.Bilinear, alignCorners: true);
    }

    /// <summary>The Stage C grid for an image size: <c>ceil(size / 42.67)</c>, as diffusers' prior pipeline.</summary>
    private static int StageCGridSize(int imageSize)
        => (int)Math.Ceiling(imageSize / CASCADE_RESOLUTION_MULTIPLE);

    /// <summary>
    /// The image size a Stage C grid stands for when no size was requested: the grid times 42.67, rounded down to
    /// a multiple of the VAE's downsample factor (1024 for 24).
    /// </summary>
    private int ImageSizeForStageCGrid(int grid)
    {
        int factor = VAE.DownsampleFactor;
        int size = (int)Math.Floor(grid * CASCADE_RESOLUTION_MULTIPLE);
        return Math.Max(factor, size / factor * factor);
    }

    /// <summary>The Stage C latent shape for a pixel shape [batch, channels, height, width].</summary>
    private static int[] StageCShape(int[] shape)
        => new[] { shape[0], CASCADE_LATENT_CHANNELS, StageCGridSize(shape[2]), StageCGridSize(shape[3]) };

    private void ValidateImageSize(int height, int width)
    {
        int factor = VAE.DownsampleFactor;
        if (height < factor || width < factor)
            throw new ArgumentOutOfRangeException(nameof(height),
                $"The image must be at least {factor}x{factor} (the VAE's downsample factor); got {height}x{width}.");
    }

    /// <summary>
    /// A deterministic seed for the Stage B noise, read off the Stage C latent (its sum and sum of squares).
    /// </summary>
    private int StageBSeed(Tensor<T> prior)
    {
        double sum = NumOps.ToDouble(Engine.TensorSum(prior));
        double sumOfSquares = NumOps.ToDouble(Engine.TensorSum(Engine.TensorSquare(prior)));
        unchecked
        {
            long bits = BitConverter.DoubleToInt64Bits(sum) * 31 + BitConverter.DoubleToInt64Bits(sumOfSquares);
            return (int)(bits ^ (bits >> 32)) & int.MaxValue;
        }
    }

    #endregion

    #region IParameterizable Implementation



    #endregion

    #region ICloneable Implementation

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Stable Cascade",
            Version = "1.0",
            Description = "Stable Cascade (Würstchen v3) three-stage cascaded latent diffusion model with extreme 42:1 compression",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "cascaded-latent-diffusion");
        metadata.SetProperty("base_model", "Stable Cascade");
        metadata.SetProperty("text_encoder", "CLIP ViT-G/14");
        metadata.SetProperty("cross_attention_dim", CASCADE_CROSS_ATTENTION_DIM);
        metadata.SetProperty("prior_latent_channels", CASCADE_LATENT_CHANNELS);
        metadata.SetProperty("decoder_latent_channels", CASCADE_STAGE_B_LATENT_CHANNELS);
        metadata.SetProperty("compression_ratio", CASCADE_VAE_SCALE_FACTOR);
        metadata.SetProperty("default_resolution", DefaultWidth);

        return metadata;
    }

    #endregion
}
