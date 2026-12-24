using System.Diagnostics.CodeAnalysis;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Control;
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

namespace AiDotNet.Diffusion.ThreeD;

/// <summary>
/// Zero-1-to-3 model for novel view synthesis from a single image.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Zero-1-to-3 (Zero123) generates new viewpoints of an object from just a single
/// input image. It uses camera pose conditioning to control the viewpoint change,
/// enabling 3D-aware image generation without explicit 3D reconstruction.
/// </para>
/// <para>
/// <b>For Beginners:</b> Zero123 is like having a magical camera that can show you
/// what an object looks like from different angles, even though you only gave it
/// one photograph.
///
/// What it does:
/// - Takes a single image of an object
/// - Generates images of that same object from different viewpoints
/// - Works with any object: cars, furniture, animals, etc.
///
/// Input parameters:
/// - Image: The original photo of the object
/// - Camera rotation: How much to rotate the view (polar/azimuth angles)
/// - Scale change: How close/far to zoom
///
/// Use cases:
/// - E-commerce: Show products from multiple angles
/// - 3D reconstruction: Generate training data for 3D models
/// - AR/VR: Create object previews from any angle
/// - Game development: Generate sprite variations
/// </para>
/// <para>
/// Technical details:
/// - Fine-tuned from Stable Diffusion
/// - Uses CLIP image encoder for conditioning
/// - Camera pose embedding via sinusoidal encoding
/// - Supports arbitrary viewpoint changes
/// - Can be used iteratively for 360° reconstruction
///
/// Reference: Liu et al., "Zero-1-to-3: Zero-shot One Image to 3D Object", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Zero123 model
/// var zero123 = new Zero123Model&lt;float&gt;();
///
/// // Generate novel view
/// var inputImage = ImageHelper&lt;float&gt;.LoadImage("object.png");
/// var novelView = zero123.GenerateNovelView(
///     inputImage: inputImage,
///     polarAngle: 30.0,    // Rotate up 30 degrees
///     azimuthAngle: 45.0,  // Rotate right 45 degrees
///     radiusChange: 0.0);  // Keep same distance
///
/// // Generate multiple views for 3D reconstruction
/// var views = zero123.Generate360Views(inputImage, numViews: 8);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.ThreeDGeneration)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Zero-1-to-3: Zero-shot One Image to 3D Object", "https://arxiv.org/abs/2303.11328", Year = 2023, Authors = "Liu et al.")]
public partial class Zero123Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_vae);
        RegisterParameterComponent(_imageEncoder);
        RegisterParameterComponent(_cameraProjection);
    }

    #region Constants

    /// <summary>
    /// Number of latent channels in the VAE representation.
    /// </summary>
    /// <remarks>
    /// Zero123 uses the same 4-channel latent space as Stable Diffusion,
    /// encoding color, texture, edge, and structural information.
    /// </remarks>
    private const int Z123_LATENT_CHANNELS = 4;

    /// <summary>
    /// Spatial downsampling factor of the VAE.
    /// </summary>
    /// <remarks>
    /// The VAE compresses images by 8x spatially, so a 256x256 image
    /// becomes a 32x32 latent representation.
    /// </remarks>
    private const int Z123_VAE_SCALE_FACTOR = 8;

    /// <summary>
    /// Default image size for Zero123 generation.
    /// </summary>
    /// <remarks>
    /// Zero123 was trained on 256x256 images. This is the recommended
    /// resolution for best results.
    /// </remarks>
    private const int DEFAULT_IMAGE_SIZE = 256;

    #endregion

    #region Fields

    /// <summary>
    /// The U-Net noise predictor.
    /// </summary>
    private UNetNoisePredictor<T> _unet;

    /// <summary>
    /// The VAE for encoding/decoding.
    /// </summary>
    private StandardVAE<T> _vae;

    /// <summary>
    /// The image encoder for conditioning.
    /// </summary>
    private ImageEncoder<T> _imageEncoder;

    /// <summary>
    /// The learned projection of [CLIP image embedding, relative camera pose] back to the embedding width
    /// (Liu et al. 2023, section 3.2).
    /// </summary>
    private Zero123CameraProjection<T> _cameraProjection;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => null;

    /// <inheritdoc />
    public override int LatentChannels => Z123_LATENT_CHANNELS;

    /// <inheritdoc />

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of Zero123Model with full customization support.
    /// </summary>
    /// <param name="architecture">Optional neural network architecture for custom layer configuration.</param>
    /// <param name="options">Configuration options.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="unet">Optional custom U-Net.</param>
    /// <param name="vae">Optional custom VAE.</param>
    /// <param name="imageSize">Image size for generation.</param>
    /// <param name="seed">Optional random seed.</param>
    public Zero123Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        int imageSize = DEFAULT_IMAGE_SIZE,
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
        InitializeLayers(unet, vae, seed);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the U-Net, VAE, image encoder, and camera pose encoder.
    /// </summary>
    [MemberNotNull(nameof(_unet), nameof(_vae), nameof(_imageEncoder), nameof(_cameraProjection))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        StandardVAE<T>? vae,
        int? seed)
    {
        // The CLIP image embedding is the U-Net's cross-attention context, so one width serves the image encoder, the
        // camera projection's output and the U-Net's context; unset, it is the paper's 768.
        int embedDim = ImageEncoderSize.HiddenSize ?? 768;

        // U-Net with doubled input channels for concatenated input latent
        _unet = unet ?? new UNetNoisePredictor<T>(
            inputChannels: Z123_LATENT_CHANNELS + Z123_LATENT_CHANNELS,
            outputChannels: Z123_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: embedDim,
            architecture: Architecture,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        // Standard SD 1.5 VAE
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: Z123_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);

        // CLIP image encoder for conditioning
        _imageEncoder = new ImageEncoder<T>(
            imageSize: 224,
            patchSize: 16,
            embedDim: embedDim,
            numLayers: ImageEncoderSize.NumLayers ?? 12,
            numHeads: ImageEncoderSize.NumHeads ?? 12,
            seed: seed);

        // Camera conditioning: the image embedding concatenated with the relative pose, projected back to its width.
        _cameraProjection = new Zero123CameraProjection<T>(embedDim);
    }

    #endregion

    #region Generation Methods

    /// <summary>
    /// Generates a novel view of an object.
    /// </summary>
    /// <param name="inputImage">The input image of the object.</param>
    /// <param name="polarAngle">Polar angle change in degrees (vertical rotation).</param>
    /// <param name="azimuthAngle">Azimuth angle change in degrees (horizontal rotation).</param>
    /// <param name="radiusChange">Change in camera distance (0 = same distance), the paper's delta r.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated novel view image.</returns>
    public virtual Tensor<T> GenerateNovelView(
        Tensor<T> inputImage,
        double polarAngle,
        double azimuthAngle,
        double radiusChange = 0.0,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var conditioning = BuildConditioning(inputImage, polarAngle, azimuthAngle, radiusChange);

        // Encode input image to latent
        var inputLatent = EncodeToLatent(inputImage);

        // Get dimensions
        var height = inputImage.Shape.Length > 2 ? inputImage.Shape[^2] : DEFAULT_IMAGE_SIZE;
        var width = inputImage.Shape[^1];
        var latentHeight = height / Z123_VAE_SCALE_FACTOR;
        var latentWidth = width / Z123_VAE_SCALE_FACTOR;
        var latentShape = new[] { 1, Z123_LATENT_CHANNELS, latentHeight, latentWidth };

        // Initialize noise
        var rng = CreateInferenceRng(seed);
        var latents = SampleNoiseTensor(latentShape, rng);

        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;

        // Set up scheduler
        SetSchedulerTimesteps(InferenceSteps(numInferenceSteps), latentShape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            latents = DenoiseStep(latents, timestep, modelInput =>
            {
                // Concatenate input latent with noise latent
                var concatenatedLatent = ConcatenateLatents(modelInput, inputLatent);

                Tensor<T> noisePrediction;

                if (effectiveGuidanceScale > 1.0)
                {
                    // The unconditional branch drops both conditions, as the reference sampler does: a zero cross-attention
                    // context and a zero input-view latent.
                    var uncondLatent = ConcatenateLatents(modelInput, new Tensor<T>(inputLatent.Shape.ToArray()));
                    var uncondConditioning = new Tensor<T>(conditioning.Shape.ToArray());

                    var condPred = _unet.PredictNoise(concatenatedLatent, timestep, conditioning);
                    var uncondPred = _unet.PredictNoise(uncondLatent, timestep, uncondConditioning);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, effectiveGuidanceScale);
                }
                else
                {
                    noisePrediction = _unet.PredictNoise(concatenatedLatent, timestep, conditioning);
                }
                return noisePrediction;
            });
        }

        return DecodeFromLatent(latents);
    }

    /// <summary>
    /// Generates multiple views around an object (360° views).
    /// </summary>
    /// <param name="inputImage">The input image.</param>
    /// <param name="numViews">Number of views to generate.</param>
    /// <param name="polarAngle">Fixed polar angle for all views.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Guidance scale.</param>
    /// <param name="seed">Random seed.</param>
    /// <returns>List of generated views.</returns>
    public virtual List<Tensor<T>> Generate360Views(
        Tensor<T> inputImage,
        int numViews = 8,
        double polarAngle = 0.0,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var views = new List<Tensor<T>>();
        var azimuthStep = 360.0 / numViews;

        for (int i = 0; i < numViews; i++)
        {
            var azimuth = i * azimuthStep;
            int? viewSeed = seed.HasValue ? seed.Value + i : (int?)null;

            var view = GenerateNovelView(
                inputImage,
                polarAngle,
                azimuth,
                radiusChange: 0.0,
                InferenceSteps(numInferenceSteps),
                guidanceScale,
                viewSeed);

            views.Add(view);
        }

        return views;
    }

    /// <summary>
    /// Generates views at multiple elevation angles.
    /// </summary>
    /// <param name="inputImage">The input image.</param>
    /// <param name="azimuthAngles">List of azimuth angles.</param>
    /// <param name="polarAngles">List of polar angles.</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 50.</param>
    /// <param name="guidanceScale">Guidance scale.</param>
    /// <param name="seed">Random seed.</param>
    /// <returns>List of generated views.</returns>
    public virtual List<Tensor<T>> GenerateMultipleViews(
        Tensor<T> inputImage,
        double[] azimuthAngles,
        double[] polarAngles,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var views = new List<Tensor<T>>();

        for (int i = 0; i < azimuthAngles.Length; i++)
        {
            var polar = i < polarAngles.Length ? polarAngles[i] : 0.0;
            int? viewSeed = seed.HasValue ? seed.Value + i : (int?)null;

            var view = GenerateNovelView(
                inputImage,
                polar,
                azimuthAngles[i],
                radiusChange: 0.0,
                InferenceSteps(numInferenceSteps),
                guidanceScale,
                viewSeed);

            views.Add(view);
        }

        return views;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// The cross-attention conditioning for a novel view (Liu et al. 2023, section 3.2): the input view's single pooled
    /// CLIP image embedding joined with the relative camera pose and projected back to the embedding width, one token,
    /// [1, embedDim].
    /// </summary>
    internal Tensor<T> BuildConditioning(Tensor<T> inputImage, double polarAngle, double azimuthAngle, double radiusChange)
        => CombineEmbeddings(_imageEncoder.EncodePooled(inputImage), polarAngle, azimuthAngle, radiusChange);

    /// <summary>The image encoder.</summary>
    internal ImageEncoder<T> ConditioningImageEncoder => _imageEncoder;

    /// <summary>
    /// Joins the image embedding with the relative camera pose and projects it back to the embedding width.
    /// </summary>
    internal Tensor<T> CombineEmbeddings(
        Tensor<T> imageEmbedding, double polarAngle, double azimuthAngle, double radiusChange)
        => _cameraProjection.Combine(imageEmbedding, polarAngle, azimuthAngle, radiusChange);

    /// <summary>The camera conditioning projection.</summary>
    internal Zero123CameraProjection<T> CameraProjection => _cameraProjection;

    /// <summary>
    /// Concatenates two latent tensors along the channel dimension.
    /// </summary>
    private Tensor<T> ConcatenateLatents(Tensor<T> a, Tensor<T> b)
    {
        // Concatenate along channel dimension (axis 1) using hardware-accelerated engine
        return Engine.TensorConcatenate<T>(new[] { a, b }, axis: 1);
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    #endregion

    #region IParameterizable Implementation



    #endregion

    #region ICloneable Implementation

    #endregion
}

/// <summary>
/// Zero-1-to-3's camera conditioning (Liu et al. 2023, section 3.2): the input view's image embedding concatenated with
/// the relative camera pose (delta polar, sin delta azimuth, cos delta azimuth, delta radius) and passed through a
/// learned linear projection back to the embedding width.
/// </summary>
/// <remarks>
/// <para>
/// The polar change is in radians and the azimuth enters through its sine and cosine, so a full turn maps to the same
/// pose; the radius change is the difference in camera distance. This is the reference implementation's
/// <c>T = [radians(delta polar), sin(radians(delta azimuth)), cos(radians(delta azimuth)), delta radius]</c> and its
/// <c>cc_projection</c> linear layer.
/// </para>
/// <para>
/// Like the reference <c>cc_projection</c>, the projection starts as the identity on the embedding and zero on the pose,
/// so before fine-tuning the conditioning is exactly the image embedding the base model was trained with.
/// </para>
/// <para>
/// Zero123 gives it one token, the pooled image embedding, as the reference does. Given several tokens, the projection
/// is applied to each, with the same pose appended to each.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
public class Zero123CameraProjection<T> : IParameterSource<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The number of pose values appended to the embedding.</summary>
    public const int PoseSize = 4;

    private readonly int _embedDim;
    private readonly DenseLayer<T> _projection;

    /// <summary>The embedding width the projection reads (without the pose) and writes.</summary>
    public int EmbedDim => _embedDim;

    /// <summary>Gets the number of parameters: an (embedDim + 4) x embedDim weight and an embedDim bias.</summary>
    public long ParameterCount => _projection.ParameterCount;

    /// <summary>
    /// Initializes the projection as the identity on the embedding and zero on the pose.
    /// </summary>
    /// <param name="embedDim">The image embedding width.</param>
    public Zero123CameraProjection(int embedDim = 768)
    {
        if (embedDim <= 0) throw new ArgumentOutOfRangeException(nameof(embedDim));
        _embedDim = embedDim;
        _projection = new DenseLayer<T>(embedDim, (IActivationFunction<T>?)null);
        _projection.ResolveShapesOnly(new[] { embedDim + PoseSize });

        // Weights are [input, output] followed by the bias: the identity block maps embedding feature i to output i.
        var initial = new T[checked((int)_projection.ParameterCount)];
        for (int i = 0; i < initial.Length; i++) initial[i] = NumOps.Zero;
        for (int i = 0; i < embedDim; i++) initial[i * embedDim + i] = NumOps.One;
        _projection.SetParameters(new Vector<T>(initial));
    }

    /// <summary>
    /// The relative camera pose as the four values the projection reads.
    /// </summary>
    /// <param name="polarAngle">Polar angle change in degrees.</param>
    /// <param name="azimuthAngle">Azimuth angle change in degrees.</param>
    /// <param name="radiusChange">Change in camera distance.</param>
    public static T[] PoseVector(double polarAngle, double azimuthAngle, double radiusChange)
    {
        double polar = polarAngle * Math.PI / 180.0;
        double azimuth = azimuthAngle * Math.PI / 180.0;
        return new[]
        {
            NumOps.FromDouble(polar),
            NumOps.FromDouble(Math.Sin(azimuth)),
            NumOps.FromDouble(Math.Cos(azimuth)),
            NumOps.FromDouble(radiusChange),
        };
    }

    /// <summary>
    /// Appends the pose to each embedding token and projects back to the embedding width.
    /// </summary>
    /// <param name="imageEmbedding">The image embedding, [tokens, embedDim] or [batch, tokens, embedDim].</param>
    /// <param name="polarAngle">Polar angle change in degrees.</param>
    /// <param name="azimuthAngle">Azimuth angle change in degrees.</param>
    /// <param name="radiusChange">Change in camera distance.</param>
    /// <returns>The conditioning, shaped like <paramref name="imageEmbedding"/>.</returns>
    public Tensor<T> Combine(Tensor<T> imageEmbedding, double polarAngle, double azimuthAngle, double radiusChange)
    {
        if (imageEmbedding is null) throw new ArgumentNullException(nameof(imageEmbedding));
        var shape = imageEmbedding.Shape.ToArray();
        if (shape.Length < 2 || shape[^1] != _embedDim)
            throw new ArgumentException(
                $"The image embedding must end in its width {_embedDim}; got [{string.Join(", ", shape)}].",
                nameof(imageEmbedding));

        int tokens = imageEmbedding.Length / _embedDim;
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var flat = engine.Reshape(imageEmbedding, new[] { tokens, _embedDim });

        var pose = new Tensor<T>(new[] { 1, PoseSize }, new Vector<T>(PoseVector(polarAngle, azimuthAngle, radiusChange)));
        var poseRows = engine.TensorBroadcastTo(pose, new[] { tokens, PoseSize });

        var joined = engine.TensorConcatenate<T>(new[] { flat, poseRows }, axis: 1);
        var projected = _projection.Forward(joined);
        return engine.Reshape(projected, shape);
    }

    /// <inheritdoc />
    public Vector<T> GetParameters() => _projection.GetParameters();

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        _projection.SetParameters(parameters);
    }
}
