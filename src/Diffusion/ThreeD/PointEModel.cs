using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion.ThreeD;

/// <summary>
/// Point-E model for text-to-3D point cloud generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Point-E is OpenAI's model for generating 3D point clouds from text descriptions.
/// It uses a two-stage pipeline: first generating a synthetic view of the object,
/// then generating a point cloud conditioned on that view.
/// </para>
/// <para>
/// <b>For Beginners:</b> Point-E creates 3D objects as "point clouds" - collections
/// of colored points in 3D space that form a shape:
///
/// What is a point cloud?
/// - Thousands of 3D points (X, Y, Z coordinates)
/// - Each point can have a color (R, G, B)
/// - Together they form the surface of an object
/// - Like a very detailed dot-to-dot drawing in 3D
///
/// Example: "A red chair"
/// 1. Point-E first imagines what the chair looks like (synthetic image)
/// 2. Then generates 4096 points forming the chair shape
/// 3. Points are colored red where appropriate
/// 4. Result: A 3D point cloud you can view from any angle
///
/// Use cases:
/// - 3D modeling: Quick prototypes for games, VR, AR
/// - Visualization: Create 3D representations from descriptions
/// - Dataset creation: Generate synthetic 3D training data
/// </para>
/// <para>
/// Technical specifications:
/// - Default point count: 4096 (can generate 1024, 4096, or 16384)
/// - Coordinate range: [-1, 1] normalized
/// - Color: RGB values [0, 1]
/// - Two-stage: Image generation + point cloud diffusion
/// - Inference: ~40 steps for image, ~64 for point cloud
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Point-E model
/// var pointE = new PointEModel&lt;float&gt;();
///
/// // Generate a point cloud from text
/// var pointCloud = pointE.GeneratePointCloud(
///     prompt: "A wooden chair",
///     numPoints: 4096,
///     numInferenceSteps: 64,
///     guidanceScale: 3.0);
///
/// // pointCloud shape: [1, 4096, 6] - XYZ + RGB per point
///
/// // Generate from an image
/// var image = ImageHelper&lt;float&gt;.LoadImage("chair_photo.jpg");
/// var fromImage = pointE.GenerateFromImage(image, numPoints: 4096);
///
/// // Export to PLY file for viewing in 3D software
/// // pointCloud is the result tensor — write it out with your own encoder.
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.ThreeDGeneration)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Point-E: A System for Generating 3D Point Clouds from Complex Prompts", "https://arxiv.org/abs/2212.08751", Year = 2022, Authors = "Nichol et al.")]
public partial class PointEModel<T> : ThreeDDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_pointCloudPredictor);
    }

    #region Constants

    /// <summary>
    /// Standard Point-E point counts.
    /// </summary>
    public static class PointCounts
    {
        /// <summary>Low resolution: 1024 points.</summary>
        public const int Low = 1024;

        /// <summary>Medium resolution: 4096 points (default).</summary>
        public const int Medium = 4096;

        /// <summary>High resolution: 16384 points.</summary>
        public const int High = 16384;
    }

    /// <summary>
    /// Standard Point-E latent channels.
    /// </summary>
    /// <remarks>
    /// Point-E uses 6 channels per point: 3 for XYZ coordinates and 3 for RGB color.
    /// This allows each point to carry both position and appearance information.
    /// </remarks>
    private const int POINTE_LATENT_CHANNELS = 6;

    /// <summary>
    /// Default hidden size for the DiT transformer predictor.
    /// </summary>
    /// <remarks>
    /// The Point-E transformer uses a 512-dimensional hidden space for processing
    /// point cloud tokens during denoising. This balances quality with efficiency
    /// for the relatively simple per-point representation.
    /// </remarks>
    private const int POINTE_HIDDEN_SIZE = 512;

    /// <summary>
    /// Default number of transformer layers.
    /// </summary>
    /// <remarks>
    /// Point-E uses 12 transformer layers, which provides sufficient depth for
    /// learning spatial relationships between points without excessive computation.
    /// </remarks>
    private const int POINTE_NUM_LAYERS = 12;

    /// <summary>
    /// Default number of attention heads.
    /// </summary>
    /// <remarks>
    /// 8 attention heads allow the model to attend to different spatial relationships
    /// simultaneously (e.g., local geometry, global structure, color consistency).
    /// </remarks>
    private const int POINTE_NUM_HEADS = 8;

    /// <summary>
    /// Context dimension for conditioning (CLIP embedding size).
    /// </summary>
    /// <remarks>
    /// Matches the CLIP ViT-L/14 output dimension (1024), which provides rich
    /// semantic features for text and image conditioning.
    /// </remarks>
    private const int POINTE_CONTEXT_DIM = 1024;

    #endregion

    #region Fields

    /// <summary>
    /// The point cloud noise predictor (transformer-based).
    /// </summary>
    private DiTNoisePredictor<T> _pointCloudPredictor;

    /// <summary>
    /// The image generator for the first stage (optional).
    /// </summary>
    /// <remarks>
    /// Conditional, not merely nullable (AIDN090). Two-stage generation is opt-in, so a caller that
    /// supplies no image generator leaves this null for the model's whole life. Without the
    /// declaration the generated component registers with the default <c>Construction</c>
    /// availability, and <c>ParameterComponentRegistry</c> reads a null Construction component as
    /// <c>ShapeDeferred</c> — an unresolved trainable shape. That made <c>ParameterCount</c> throw
    /// <c>ParameterLayoutNotReadyException</c> on every default-constructed PointE model even though
    /// the other 81 slots were fully resolved.
    /// </remarks>
    [TrainableParameter(Optional = true)]
    private readonly ILatentDiffusionModel<T>? _imageGenerator;

    /// <summary>
    /// The conditioning module (CLIP for text/image encoding).
    /// </summary>
    private readonly IConditioningModule<T>? _conditioner;

    /// <summary>
    /// Standard VAE for image encoding (used in image-to-3D).
    /// </summary>
    private StandardVAE<T>? _imageVAE;

    /// <summary>
    /// Whether to use the two-stage pipeline.
    /// </summary>
    private readonly bool _useTwoStage;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _pointCloudPredictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _imageVAE ?? CreateDummyVAE();

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => POINTE_LATENT_CHANNELS;

    /// <inheritdoc />
    public override bool SupportsPointCloud => true;

    /// <inheritdoc />
    public override bool SupportsMesh => false;

    /// <inheritdoc />
    public override bool SupportsTexture => true;

    /// <inheritdoc />
    public override bool SupportsNovelView => false;

    /// <inheritdoc />
    public override bool SupportsScoreDistillation => false;

    /// <summary>
    /// Gets the point cloud predictor.
    /// </summary>
    public DiTNoisePredictor<T> PointCloudPredictor => _pointCloudPredictor;

    /// <summary>
    /// Gets whether this model uses two-stage generation.
    /// </summary>
    public bool UsesTwoStage => _useTwoStage;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new Point-E model with full customization support.
    /// </summary>
    /// <param name="architecture">Optional neural network architecture for custom layer configuration.</param>
    /// <param name="options">Configuration options.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="pointCloudPredictor">Optional custom point cloud predictor.</param>
    /// <param name="imageGenerator">Optional image generator for two-stage pipeline.</param>
    /// <param name="conditioner">Optional conditioning module.</param>
    /// <param name="defaultPointCount">Default number of points.</param>
    /// <param name="useTwoStage">Whether to use two-stage generation.</param>
    /// <param name="seed">Optional random seed.</param>
    public PointEModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? pointCloudPredictor = null,
        ILatentDiffusionModel<T>? imageGenerator = null,
        IConditioningModule<T>? conditioner = null,
        int defaultPointCount = 4096,
        bool useTwoStage = true,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1024,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            defaultPointCount,
            architecture)
    {
        _useTwoStage = useTwoStage;
        _imageGenerator = imageGenerator;
        _conditioner = conditioner;

        InitializeLayers(pointCloudPredictor, seed);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the point cloud predictor and image VAE layers.
    /// </summary>
    [MemberNotNull(nameof(_pointCloudPredictor))]
    private void InitializeLayers(DiTNoisePredictor<T>? pointCloudPredictor, int? seed)
    {
        // Zero start of point-e's transformer.py: output_proj.
        _pointCloudPredictor = pointCloudPredictor ?? new DiTNoisePredictor<T>(
            inputChannels: POINTE_LATENT_CHANNELS,
            hiddenSize: PredictorSize.HiddenSize ?? POINTE_HIDDEN_SIZE,
            numLayers: PredictorSize.NumLayers ?? POINTE_NUM_LAYERS,
            numHeads: PredictorSize.NumHeads ?? POINTE_NUM_HEADS,
            patchSize: 1,
            contextDim: POINTE_CONTEXT_DIM,
            seed: seed) { ZeroStart = DiTZeroStart.Output };

        _imageVAE = new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: 4,
            baseChannels: VaeSize.BaseChannels ?? 64,
            seed: seed,
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2);
    }

    #endregion

    /// <summary>
    /// Creates a dummy VAE for interface compliance (Point-E uses point cloud directly).
    /// </summary>
    private StandardVAE<T> CreateDummyVAE()
    {
        return new StandardVAE<T>();
    }

    /// <summary>
    /// Returns the denoised sample unchanged (it is not an image latent); image latents still decode through the image VAE.
    /// </summary>
    /// <exception cref="ArgumentException">The tensor is neither a sample of this model nor an image latent.</exception>
    /// <remarks>
    /// Point-E (Nichol et al., 2022) diffuses the coloured point cloud itself (XYZ + RGB per point); there is no latent
    /// autoencoder in its pipeline, so the denoised sample already is the output. The <see cref="VAE"/> only encodes conditioning images, and it reads 4-channel latents, so routing a
    /// 6-channel sample through it (as the generic pixel-shape <c>Generate</c> does) would fail.
    /// </remarks>
    public override Tensor<T> DecodeFromLatent(Tensor<T> latent)
    {
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        // An image latent from EncodeToLatent ([B, VAE channels, h, w]) still decodes through the image VAE, so the
        // ILatentDiffusionModel encode/decode round trip holds; only the model's own samples pass through.
        int imageLatentChannels = VAE.LatentChannels;
        if (latent.Rank == 4 && latent.Shape[1] == imageLatentChannels && imageLatentChannels != LatentChannels)
            return base.DecodeFromLatent(latent);
        RequireOwnSample(latent);
        return latent;
    }

    #region Generation Methods

    /// <summary>
    /// Not supported: image-to-3D is not part of this model's published pipeline.
    /// </summary>
    /// <remarks>
    /// Point-E (Nichol et al., 2022) maps an image to a coloured point cloud; its meshes come from a separately
    /// trained SDF regression model that this implementation does not include (SupportsMesh is false), so
    /// image-to-mesh is not available.
    /// </remarks>
    /// <exception cref="NotSupportedException">Always; the message names the supported entry point.</exception>
    public override Mesh3D<T> ImageTo3D(
        Tensor<T> inputImage,
        int numViews = 4,
        int numInferenceSteps = 50,
        double guidanceScale = 3.0,
        int? seed = null)
        => throw new NotSupportedException(ImageTo3DUnsupportedMessage);

    /// <summary>The reason <see cref="ImageTo3D"/> is unsupported, naming the supported entry point.</summary>
    internal const string ImageTo3DUnsupportedMessage =
        "Point-E's image-to-3D output is a point cloud; use GenerateFromImage. Image-to-mesh needs Point-E's separate SDF regression model, which is not implemented.";


    /// <summary>
    /// Generates a colored point cloud from a text prompt.
    /// </summary>
    /// <param name="prompt">Text description of the 3D object.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="numPoints">Number of points to generate.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Point cloud tensor [1, numPoints, 6] with XYZ + RGB per point.</returns>
    public override Tensor<T> GeneratePointCloud(
        string prompt,
        string? negativePrompt = null,
        int? numPoints = null,
        int numInferenceSteps = 64,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        var effectiveNumPoints = numPoints ?? DefaultPointCount;
        var useCFG = guidanceScale > 1.0 && _pointCloudPredictor.SupportsCFG;

        // Get conditioning
        Tensor<T>? promptEmbedding = null;
        Tensor<T>? negativeEmbedding = null;

        if (_conditioner != null)
        {
            var promptTokens = _conditioner.Tokenize(prompt);
            promptEmbedding = _conditioner.EncodeText(promptTokens);

            if (useCFG)
            {
                negativeEmbedding = !string.IsNullOrEmpty(negativePrompt)
                    ? _conditioner.EncodeText(_conditioner.Tokenize(negativePrompt ?? string.Empty))
                    : _conditioner.GetUnconditionalEmbedding(1);
            }
        }

        // If two-stage, first generate synthetic image (simplified here)
        Tensor<T>? imageCondition = null;
        if (_useTwoStage && _imageGenerator != null)
        {
            var syntheticImage = _imageGenerator.GenerateFromText(
                prompt, negativePrompt, 256, 256, 40, guidanceScale, seed);
            imageCondition = EncodeImageCondition(syntheticImage);
        }

        // Combine image and text conditioning
        var conditioning = CombineConditions(promptEmbedding, imageCondition);

        // Generate point cloud
        // Shape: [batch, numPoints, 6] for XYZ + RGB
        var pointCloudShape = new[] { 1, effectiveNumPoints, POINTE_LATENT_CHANNELS };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var points = SampleNoiseTensor(pointCloudShape, rng);

        // Set up scheduler
        SetSchedulerTimesteps(numInferenceSteps, pointCloudShape);
        points = ScaleInitialNoise(points);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            points = DenoiseStep(points, timestep, modelInput =>
            {
                // Reshape for transformer: [batch, numPoints, 6] -> process through DiT
                Tensor<T> noisePrediction;

                if (useCFG && negativeEmbedding != null)
                {
                    var condPred = PredictPointNoise(modelInput, timestep, conditioning);
                    var uncondPred = PredictPointNoise(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else
                {
                    noisePrediction = PredictPointNoise(modelInput, timestep, conditioning);
                }
                return noisePrediction;
            });
        }

        // Normalize coordinates to [-1, 1] and colors to [0, 1]
        return NormalizePointCloud(points);
    }

    /// <summary>
    /// Generates a point cloud from an image.
    /// </summary>
    /// <param name="image">Input image tensor [batch, channels, height, width].</param>
    /// <param name="numPoints">Number of points to generate.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Point cloud tensor [1, numPoints, 6].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates a 3D model from a single photo:
    ///
    /// Input: A photo of a mug from the front
    /// Output: A 3D point cloud of the mug, viewable from all angles
    ///
    /// How it works:
    /// 1. The image is encoded to understand what's in it
    /// 2. Point-E uses this encoding to guide 3D generation
    /// 3. The diffusion process creates points that match the image
    ///
    /// Limitations:
    /// - Only sees one angle, so back of objects is "imagined"
    /// - Works best with centered, simple objects
    /// - May not capture fine details
    /// </para>
    /// </remarks>
    public virtual Tensor<T> GenerateFromImage(
        Tensor<T> image,
        int? numPoints = null,
        int numInferenceSteps = 64,
        int? seed = null)
    {
        var effectiveNumPoints = numPoints ?? DefaultPointCount;

        // Encode image for conditioning
        var imageCondition = EncodeImageCondition(image);

        // Generate point cloud
        var pointCloudShape = new[] { 1, effectiveNumPoints, POINTE_LATENT_CHANNELS };
        var rng = CreateInferenceRng(seed);
        var points = SampleNoiseTensor(pointCloudShape, rng);

        SetSchedulerTimesteps(numInferenceSteps, pointCloudShape);
        points = ScaleInitialNoise(points);

        foreach (var timestep in Scheduler.Timesteps)
        {
            points = DenoiseStep(points, timestep, modelInput =>
            {
                var noisePrediction = PredictPointNoise(modelInput, timestep, imageCondition);
                return noisePrediction;
            });
        }

        return NormalizePointCloud(points);
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Predicts noise for point cloud denoising.
    /// </summary>
    private Tensor<T> PredictPointNoise(Tensor<T> points, int timestep, Tensor<T>? conditioning)
    {
        // Reshape points for transformer if needed
        // DiT expects [batch, seq, hidden] - points are [batch, numPoints, 6]
        return _pointCloudPredictor.PredictNoise(points, timestep, conditioning);
    }

    /// <summary>
    /// Encodes an image for conditioning.
    /// </summary>
    private Tensor<T> EncodeImageCondition(Tensor<T> image)
    {
        if (_imageVAE == null)
            throw new InvalidOperationException("Image VAE not initialized.");

        // Encode image and flatten for conditioning
        var latent = _imageVAE.Encode(image, sampleMode: false);

        // Flatten to conditioning vector
        var flatSize = latent.Length;
        return new Tensor<T>(new[] { 1, 1, flatSize }, latent.ToVector());
    }

    /// <summary>
    /// Combines text and image conditions.
    /// </summary>
    private Tensor<T>? CombineConditions(Tensor<T>? textCondition, Tensor<T>? imageCondition)
    {
        if (textCondition == null && imageCondition == null)
            return null;

        if (textCondition == null)
            return imageCondition;

        if (imageCondition == null)
            return textCondition;

        // Concatenate along feature dimension
        var textShape = textCondition._shape;
        var imgShape = imageCondition._shape;

        var batch = textShape[0];
        var textSeqLen = textShape[1];
        var textDim = textShape[2];
        var imgSeqLen = imgShape[1];
        var imgDim = imgShape[2];
        var seqLen = Math.Max(textSeqLen, imgSeqLen);
        var totalDim = textDim + imgDim;

        var result = new Tensor<T>(new[] { batch, seqLen, totalDim });
        var resultSpan = result.AsWritableSpan();
        var textSpan = textCondition.AsSpan();
        var imgSpan = imageCondition.AsSpan();

        // Correctly map 3D indices for concatenation along feature dimension
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < seqLen; s++)
            {
                for (int d = 0; d < totalDim; d++)
                {
                    int resultIdx = b * seqLen * totalDim + s * totalDim + d;

                    if (d < textDim)
                    {
                        // From text tensor (if within its sequence length)
                        if (s < textSeqLen)
                        {
                            int textIdx = b * textSeqLen * textDim + s * textDim + d;
                            resultSpan[resultIdx] = textSpan[textIdx];
                        }
                        // else: zero-padded for sequence dimension
                    }
                    else
                    {
                        // From image tensor (if within its sequence length)
                        int imgD = d - textDim;
                        if (s < imgSeqLen)
                        {
                            int imgIdx = b * imgSeqLen * imgDim + s * imgDim + imgD;
                            resultSpan[resultIdx] = imgSpan[imgIdx];
                        }
                        // else: zero-padded for sequence dimension
                    }
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Normalizes point cloud coordinates and colors.
    /// </summary>
    private new Tensor<T> NormalizePointCloud(Tensor<T> points)
    {
        // XYZ channels -> tanh in [-1, 1]; the remaining (RGB) channels -> 0.5 * (tanh + 1) in [0, 1].
        int channels = POINTE_LATENT_CHANNELS;
        int rows = points.Length / channels;
        var squashed = Engine.TensorTanh(points.Reshape(new[] { rows, channels }));
        var xyz = Engine.TensorSlice(squashed, new[] { 0, 0 }, new[] { rows, 3 });
        var rgb = Engine.TensorSlice(squashed, new[] { 0, 3 }, new[] { rows, channels - 3 });
        var colors = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(rgb, NumOps.One), NumOps.FromDouble(0.5));
        return Engine.TensorConcatenate(new[] { xyz, colors }, 1).Reshape(points._shape);
    }

    /// <summary>
    /// Converts point cloud to mesh using marching cubes (simplified).
    /// </summary>
    /// <param name="pointCloud">Point cloud tensor [1, numPoints, 6].</param>
    /// <param name="resolution">Grid resolution for marching cubes.</param>
    /// <returns>Mesh data as (vertices, faces) tuple.</returns>
    /// <remarks>
    /// This is a simplified placeholder. Real mesh conversion would use
    /// proper point cloud to mesh algorithms like Poisson reconstruction
    /// or ball pivoting.
    /// </remarks>
    public virtual (Tensor<T> Vertices, Tensor<T> Faces) ConvertToMesh(
        Tensor<T> pointCloud,
        int resolution = 64)
    {
        // Simplified: just return points as vertices with no faces
        // Real implementation would use surface reconstruction
        var vertices = new Tensor<T>(new[] { pointCloud.Shape[1], 3 });
        var faces = new Tensor<T>(new[] { 0, 3 }); // Empty faces

        var vertSpan = vertices.AsWritableSpan();
        var pointSpan = pointCloud.AsSpan();

        for (int i = 0; i < pointCloud.Shape[1]; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                var srcIdx = i * POINTE_LATENT_CHANNELS + j;
                var dstIdx = i * 3 + j;
                vertSpan[dstIdx] = pointSpan[srcIdx];
            }
        }

        return (vertices, faces);
    }

    #endregion

    #region IParameterizable Implementation





    /// <inheritdoc />
    #endregion

    #region ICloneable Implementation

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Point-E",
            Version = "1.0",
            Description = "Point-E text-to-3D point cloud generation using transformer-based diffusion",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "dit-point-cloud");
        metadata.SetProperty("latent_channels", POINTE_LATENT_CHANNELS);
        metadata.SetProperty("hidden_size", POINTE_HIDDEN_SIZE);
        metadata.SetProperty("num_layers", POINTE_NUM_LAYERS);
        metadata.SetProperty("num_heads", POINTE_NUM_HEADS);
        metadata.SetProperty("context_dim", POINTE_CONTEXT_DIM);
        metadata.SetProperty("default_point_count", DefaultPointCount);
        metadata.SetProperty("two_stage", _useTwoStage);

        return metadata;
    }

    #endregion
}
