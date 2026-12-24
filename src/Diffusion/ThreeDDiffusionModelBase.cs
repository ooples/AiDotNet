using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion;

/// <summary>
/// Base class for 3D diffusion models that generate 3D content like point clouds, meshes, and scenes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class provides common functionality for all 3D diffusion models,
/// including point cloud generation, mesh generation, image-to-3D, novel view synthesis,
/// and score distillation sampling.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation for 3D generation models like Point-E and Shap-E.
/// It extends diffusion to create 3D objects instead of 2D images.
/// </para>
/// <para>
/// Types of 3D generation:
/// - Point Clouds: Sets of 3D points that form a shape
/// - Meshes: Surfaces made of triangles (like in video games)
/// - Textured Models: Meshes with colors and materials
/// - Novel Views: New angles of an object from one image
/// </para>
/// <para>
/// How 3D diffusion works:
/// 1. Text-to-3D: Describe what you want and get a 3D model
/// 2. Image-to-3D: Turn a single photo into a full 3D model
/// 3. Score Distillation: Use 2D diffusion knowledge to guide 3D optimization
/// </para>
/// </remarks>
public abstract partial class ThreeDDiffusionModelBase<T> : LatentDiffusionModelBase<T>, I3DDiffusionModel<T>
{
    /// <summary>
    /// Default number of points in generated point clouds.
    /// </summary>
    private readonly int _defaultPointCount;

    /// <inheritdoc />
    public virtual int DefaultPointCount => _defaultPointCount;

    /// <inheritdoc />
    public abstract bool SupportsPointCloud { get; }

    /// <inheritdoc />
    public abstract bool SupportsMesh { get; }

    /// <inheritdoc />
    public abstract bool SupportsTexture { get; }

    /// <inheritdoc />
    public abstract bool SupportsNovelView { get; }

    /// <inheritdoc />
    public abstract bool SupportsScoreDistillation { get; }

    /// <summary>
    /// Gets the coordinate scale for normalizing 3D positions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Points are typically normalized to [-1, 1] or [0, 1] range.
    /// </para>
    /// </remarks>
    public virtual double CoordinateScale { get; protected set; } = 1.0;

    /// <summary>
    /// Initializes a new instance of the ThreeDDiffusionModelBase class.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="defaultPointCount">Default number of points in point clouds.</param>
    protected ThreeDDiffusionModelBase(
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        int defaultPointCount = 4096,
        NeuralNetworkArchitecture<T>? architecture = null)
        : base(options, scheduler, architecture)
    {
        _defaultPointCount = defaultPointCount;
    }

    /// <summary>
    /// The parts a model still lacks before it can turn text or an image into a shape, or null when it has them all. While
    /// parts are missing, the shared methods throw instead of returning an empty shape.
    /// </summary>
    private protected virtual string? MissingFor3D => null;

    private const string ColoredPointsInstead = "PointEModel.GeneratePointCloud makes points that already have colors.";

    private const string NewViewsInstead =
        "Use Zero123Model.GenerateNovelView or MVDreamModel.GenerateNovelViewsFromImage instead.";

    /// <summary>
    /// Whether <see cref="PointCloudToMesh"/> can build a surface. False until the reconstruction methods are implemented.
    /// </summary>
    private protected virtual bool CanReconstructSurface => false;

    private protected void RequireSupport(bool supported, string operation, string instead)
    {
        if (supported) return;
        string name = GetType().Name.Split('`')[0];
        string reason = MissingFor3D is string missing ? $" Not implemented: {missing}." : string.Empty;
        throw new NotSupportedException($"{name} can't {operation}.{reason} {instead}");
    }

    #region I3DDiffusionModel<T> Implementation

    /// <inheritdoc />
    public virtual Tensor<T> GeneratePointCloud(
        string prompt,
        string? negativePrompt = null,
        int? numPoints = null,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        RequireSupport(SupportsPointCloud && MissingFor3D is null, "generate a point cloud from text",
            "Use PointEModel.GeneratePointCloud or ShapEModel.GeneratePointCloud instead.");

        if (Conditioner == null)
            throw new InvalidOperationException("Point cloud generation requires a conditioning module.");

        var effectiveNumPoints = numPoints ?? DefaultPointCount;
        var useCFG = guidanceScale > 1.0 && NoisePredictor.SupportsCFG;

        // Encode text prompts
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        Tensor<T>? negativeEmbedding = null;
        if (useCFG)
        {
            if (!string.IsNullOrEmpty(negativePrompt))
            {
                var negTokens = Conditioner.Tokenize(negativePrompt ?? string.Empty);
                negativeEmbedding = Conditioner.EncodeText(negTokens);
            }
            else
            {
                negativeEmbedding = Conditioner.GetUnconditionalEmbedding(1);
            }
        }

        // Point cloud shape: [batch, numPoints, 3] for XYZ coordinates
        var pointCloudShape = new[] { 1, effectiveNumPoints, 3 };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var points = DiffusionNoiseHelper<T>.SampleGaussian(pointCloudShape, rng);

        // Set up scheduler
        SetSchedulerTimesteps(InferenceSteps(numInferenceSteps, fallback: 64), pointCloudShape);
        points = ScaleInitialNoise(points);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            points = DenoiseStep(points, timestep, modelInput =>
            {
                Tensor<T> noisePrediction;

                if (useCFG && negativeEmbedding != null)
                {
                    var condPred = PredictPointCloudNoise(modelInput, timestep, promptEmbedding);
                    var uncondPred = PredictPointCloudNoise(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else
                {
                    noisePrediction = PredictPointCloudNoise(modelInput, timestep, promptEmbedding);
                }
                return noisePrediction;
            });
        }

        // Normalize point cloud to coordinate scale
        return NormalizePointCloud(points);
    }

    /// <inheritdoc />
    public virtual Mesh3D<T> GenerateMesh(
        string prompt,
        string? negativePrompt = null,
        int resolution = 128,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        RequireSupport(SupportsMesh && MissingFor3D is null, "generate a mesh from text", "Use ShapEModel.GenerateMesh instead.");

        // Generate point cloud first
        var pointCloud = GeneratePointCloud(
            prompt,
            negativePrompt,
            resolution * resolution, // More points for higher resolution
            InferenceSteps(numInferenceSteps, fallback: 64),
            guidanceScale,
            seed);

        // Convert to mesh
        return PointCloudToMesh(pointCloud, SurfaceReconstructionMethod.Poisson);
    }

    /// <inheritdoc />
    public virtual Mesh3D<T> ImageTo3D(
        Tensor<T> inputImage,
        int numViews = 4,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        RequireSupport(MissingFor3D is null, "generate a mesh from an image", "Use ShapEModel.ImageTo3D instead.");

        // Generate novel views from input image
        var viewAngles = GenerateViewAngles(numViews);
        var novelViews = SynthesizeNovelViews(
            inputImage,
            viewAngles,
            InferenceSteps(numInferenceSteps, fallback: 50),
            guidanceScale,
            seed);

        // Reconstruct 3D from multiple views
        return ReconstructFromViews(novelViews, viewAngles);
    }

    /// <inheritdoc />
    public virtual Tensor<T>[] SynthesizeNovelViews(
        Tensor<T> inputImage,
        (double azimuth, double elevation)[] targetAngles,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        RequireSupport(SupportsNovelView, "synthesize new views", NewViewsInstead);

        var novelViews = new Tensor<T>[targetAngles.Length];
        var rng = CreateInferenceRng(seed);

        // Encode input image
        var imageLatent = EncodeToLatent(inputImage, sampleMode: false);

        for (int v = 0; v < targetAngles.Length; v++)
        {
            var (azimuth, elevation) = targetAngles[v];

            // Create view conditioning
            var viewEmbedding = CreateViewEmbedding(azimuth, elevation);

            // Generate noise for this view
            var latents = DiffusionNoiseHelper<T>.SampleGaussian(imageLatent._shape, rng);

            // Set up scheduler
            SetSchedulerTimesteps(InferenceSteps(numInferenceSteps, fallback: 50), imageLatent._shape);
            latents = ScaleInitialNoise(latents);

            // Denoising loop with view conditioning
            foreach (var timestep in Scheduler.Timesteps)
            {
                latents = DenoiseStep(latents, timestep, modelInput =>
                {
                    var noisePrediction = PredictNovelViewNoise(
                        modelInput, timestep, imageLatent, viewEmbedding, guidanceScale);
                    return noisePrediction;
                });
            }

            novelViews[v] = DecodeFromLatent(latents);
        }

        return novelViews;
    }

    /// <inheritdoc />
    public virtual Tensor<T> ComputeScoreDistillationGradients(
        Tensor<T> renderedViews,
        string prompt,
        int timestep,
        double guidanceScale = 100.0)
    {
        RequireSupport(SupportsScoreDistillation, "compute score distillation gradients", "Use DreamFusionModel.GenerateAsync instead, which optimizes a shape with them.");

        if (Conditioner == null)
            throw new InvalidOperationException("Score distillation requires a conditioning module.");

        // Encode prompt
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);
        var uncondEmbedding = Conditioner.GetUnconditionalEmbedding(1);

        // Encode rendered views to latent
        var latents = EncodeToLatent(renderedViews, sampleMode: false);

        // Add noise at specified timestep
        var noise = DiffusionNoiseHelper<T>.SampleGaussian(latents._shape, RandomGenerator);
        var noisyLatents = Scheduler.AddNoise(latents.ToVector(), noise.ToVector(), timestep);
        var noisyLatentsTensor = new Tensor<T>(latents._shape, noisyLatents);

        // Predict noise with and without conditioning
        var condNoisePred = NoisePredictor.PredictNoise(noisyLatentsTensor, timestep, promptEmbedding);
        var uncondNoisePred = NoisePredictor.PredictNoise(noisyLatentsTensor, timestep, uncondEmbedding);

        // Compute SDS gradient: grad = scale * (cond - uncond)
        var scaleT = NumOps.FromDouble(guidanceScale);
        var diff = Engine.TensorSubtract<T>(condNoisePred, uncondNoisePred);
        return Engine.TensorMultiplyScalar<T>(diff, scaleT);
    }

    /// <inheritdoc />
    public virtual Mesh3D<T> PointCloudToMesh(
        Tensor<T> pointCloud,
        SurfaceReconstructionMethod method = SurfaceReconstructionMethod.Poisson)
    {
        return method switch
        {
            SurfaceReconstructionMethod.Poisson => PointCloudToMeshPoisson(pointCloud),
            SurfaceReconstructionMethod.BallPivoting => PointCloudToMeshBallPivoting(pointCloud),
            SurfaceReconstructionMethod.MarchingCubes => PointCloudToMeshMarchingCubes(pointCloud),
            SurfaceReconstructionMethod.AlphaShape => PointCloudToMeshAlphaShape(pointCloud),
            _ => PointCloudToMeshPoisson(pointCloud)
        };
    }

    /// <inheritdoc />
    public virtual Tensor<T> ColorizePointCloud(
        Tensor<T> pointCloud,
        string prompt,
        int? numInferenceSteps = null,
        int? seed = null)
    {
        RequireSupport(SupportsTexture, "color a given point cloud", ColoredPointsInstead);

        if (Conditioner == null)
            throw new InvalidOperationException("Point cloud colorization requires a conditioning module.");

        var pointShape = pointCloud._shape;
        var numPoints = pointShape[1];

        // Encode prompt
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        // Generate RGB values for each point
        var colorShape = new[] { pointShape[0], numPoints, 3 }; // [batch, points, RGB]
        var rng = CreateInferenceRng(seed);
        var colors = DiffusionNoiseHelper<T>.SampleGaussian(colorShape, rng);

        // Set up scheduler
        SetSchedulerTimesteps(InferenceSteps(numInferenceSteps, fallback: 50), colorShape);
        colors = ScaleInitialNoise(colors);

        // Denoising loop for colors conditioned on points
        foreach (var timestep in Scheduler.Timesteps)
        {
            colors = DenoiseStep(colors, timestep, modelInput =>
            {
                var noisePrediction = PredictColorNoise(modelInput, timestep, pointCloud, promptEmbedding);
                return noisePrediction;
            });
        }

        // Normalize colors to [0, 1]
        colors = NormalizeColors(colors);

        // Combine points and colors: [batch, numPoints, 6] (XYZ + RGB)
        return ConcatenatePointsAndColors(pointCloud, colors);
    }

    #endregion

    #region Protected Methods for Derived Classes

    /// <summary>
    /// Predicts noise for point cloud denoising.
    /// </summary>
    protected virtual Tensor<T> PredictPointCloudNoise(
        Tensor<T> points,
        int timestep,
        Tensor<T> conditioning)
    {
        // Default: flatten point cloud and use noise predictor
        // Derived classes should override for specialized architectures
        return NoisePredictor.PredictNoise(points, timestep, conditioning);
    }

    /// <summary>
    /// Predicts noise for novel view synthesis.
    /// </summary>
    protected virtual Tensor<T> PredictNovelViewNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageLatent,
        Tensor<T> viewEmbedding,
        double guidanceScale)
    {
        // Combine image conditioning with view embedding
        var conditioning = CombineImageAndViewConditioning(imageLatent, viewEmbedding);

        // A network of another width was not built to read the image and the camera.
        RequireSupport(
            NoisePredictor.InputChannels == latents.Shape[1] && NoisePredictor.ContextDimension == conditioning.Shape[^1],
            "synthesize new views", NewViewsInstead);

        var condPred = NoisePredictor.PredictNoise(latents, timestep, conditioning);

        if (guidanceScale > 1.0 && NoisePredictor.SupportsCFG)
        {
            var uncondPred = NoisePredictor.PredictNoise(latents, timestep, null);
            return ApplyGuidance(uncondPred, condPred, guidanceScale);
        }

        return condPred;
    }

    /// <summary>
    /// Predicts noise for point cloud colorization.
    /// </summary>
    protected virtual Tensor<T> PredictColorNoise(
        Tensor<T> colors,
        int timestep,
        Tensor<T> pointCloud,
        Tensor<T> promptEmbedding)
    {
        // The network reads each point's position and noisy color (6 channels) and predicts its color noise (3 channels).
        RequireSupport(NoisePredictor.InputChannels == 6 && NoisePredictor.OutputChannels == 3,
            "color a given point cloud", ColoredPointsInstead);

        // Combine point positions with color predictions for conditioning
        var combined = ConcatenatePointsAndColors(pointCloud, colors);
        return NoisePredictor.PredictNoise(combined, timestep, promptEmbedding);
    }

    /// <summary>
    /// Creates a view embedding from azimuth and elevation angles.
    /// </summary>
    protected virtual Tensor<T> CreateViewEmbedding(double azimuth, double elevation)
    {
        // Sinusoidal embedding for camera angles: [sin(az f), cos(az f), sin(el f), cos(el f)] with the
        // frequencies f_i = exp(-i * ln(10000) / (halfDim - 1)).
        var embeddingDim = 64;
        var halfDim = embeddingDim / 4;
        var logScale = Math.Log(10000.0) / (halfDim - 1);

        var frequencies = Engine.TensorExp(Engine.TensorMultiplyScalar(
            Engine.TensorArange<T>(0.0, halfDim, 1.0), NumOps.FromDouble(-logScale)));
        var azimuthPhase = Engine.TensorMultiplyScalar(frequencies, NumOps.FromDouble(azimuth));
        var elevationPhase = Engine.TensorMultiplyScalar(frequencies, NumOps.FromDouble(elevation));
        var embedding = Engine.TensorConcatenate(new[]
        {
            Engine.TensorSin(azimuthPhase), Engine.TensorCos(azimuthPhase),
            Engine.TensorSin(elevationPhase), Engine.TensorCos(elevationPhase)
        }, 0);
        return embedding.Reshape(new[] { 1, embeddingDim });
    }

    /// <summary>
    /// Combines image latent with view embedding for conditioning.
    /// </summary>
    protected virtual Tensor<T> CombineImageAndViewConditioning(Tensor<T> imageLatent, Tensor<T> viewEmbedding)
    {
        // Simple concatenation - derived classes may implement cross-attention
        var combined = Vector<T>.Concatenate(imageLatent.ToVector(), viewEmbedding.ToVector());
        return new Tensor<T>(new[] { 1, combined.Length }, combined);
    }

    /// <summary>
    /// Generates evenly distributed view angles around an object.
    /// </summary>
    protected virtual (double azimuth, double elevation)[] GenerateViewAngles(int numViews)
    {
        var angles = new (double azimuth, double elevation)[numViews];
        var elevation = Math.PI / 6; // 30 degrees

        for (int i = 0; i < numViews; i++)
        {
            var azimuth = 2.0 * Math.PI * i / numViews;
            angles[i] = (azimuth, elevation);
        }

        return angles;
    }

    /// <summary>
    /// Reconstructs a 3D mesh from multiple view images. Models with a calibrated multi-view reconstruction
    /// override this (or <see cref="ImageTo3D"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">
    /// The model has no multi-view reconstruction. The former default returned a mesh of random sphere points that
    /// ignored the views and angles, which would pass unrelated geometry off as a reconstruction.
    /// </exception>
    protected virtual Mesh3D<T> ReconstructFromViews(Tensor<T>[] views, (double azimuth, double elevation)[] angles)
    {
        throw new NotSupportedException(
            $"{GetType().Name} does not implement multi-view reconstruction, so ImageTo3D is not available for it.");
    }

    /// <summary>
    /// Normalizes point cloud coordinates to specified range.
    /// </summary>
    protected virtual Tensor<T> NormalizePointCloud(Tensor<T> pointCloud)
    {
        // Bounding box over every point, then map the largest extent to [-scale, scale].
        int count = pointCloud.Length / 3;
        var xyz = pointCloud.Reshape(new[] { count, 3 });
        var axis = new[] { 0 };
        var maximum = Engine.ReduceMax(xyz, axis, true);
        var minimum = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(xyz), axis, true));
        T maxRange = Engine.TensorMaxValue(Engine.TensorSubtract(maximum, minimum));
        if (NumOps.LessThan(maxRange, NumOps.FromDouble(1e-6))) maxRange = NumOps.One;

        var shifted = Engine.TensorSubtract(xyz, Engine.TensorBroadcastTo(minimum, new[] { count, 3 }));
        var unit = Engine.TensorSubtractScalar(Engine.TensorDivideScalar(shifted, maxRange), NumOps.FromDouble(0.5));
        return Engine.TensorMultiplyScalar(unit, NumOps.FromDouble(2.0 * CoordinateScale)).Reshape(pointCloud._shape);
    }

    /// <summary>
    /// Normalizes color values to [0, 1] range.
    /// </summary>
    protected virtual Tensor<T> NormalizeColors(Tensor<T> colors)
    {
        // [-1, 1] -> [0, 1], clamped.
        var shifted = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(colors, NumOps.One), NumOps.FromDouble(0.5));
        return Engine.TensorClamp(shifted, NumOps.Zero, NumOps.One);
    }

    /// <summary>
    /// Concatenates point positions with RGB colors.
    /// </summary>
    protected virtual Tensor<T> ConcatenatePointsAndColors(Tensor<T> points, Tensor<T> colors)
    {
        var pointShape = points._shape;
        var numPoints = pointShape[1];

        var outputShape = new[] { pointShape[0], numPoints, 6 }; // XYZ + RGB
        var output = new Tensor<T>(outputShape);
        var outSpan = output.AsWritableSpan();
        var pointSpan = points.AsSpan();
        var colorSpan = colors.AsSpan();

        for (int b = 0; b < pointShape[0]; b++)
        {
            for (int p = 0; p < numPoints; p++)
            {
                var outIdx = b * numPoints * 6 + p * 6;
                var pointIdx = b * numPoints * 3 + p * 3;
                var colorIdx = b * numPoints * 3 + p * 3;

                // XYZ
                outSpan[outIdx] = pointSpan[pointIdx];
                outSpan[outIdx + 1] = pointSpan[pointIdx + 1];
                outSpan[outIdx + 2] = pointSpan[pointIdx + 2];

                // RGB
                outSpan[outIdx + 3] = colorSpan[colorIdx];
                outSpan[outIdx + 4] = colorSpan[colorIdx + 1];
                outSpan[outIdx + 5] = colorSpan[colorIdx + 2];
            }
        }

        return output;
    }

    #endregion

    #region Surface Reconstruction Methods

    /// <summary>
    /// Converts a point cloud to a mesh with Poisson surface reconstruction. Not implemented yet.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, unless a derived class implements it.</exception>
    protected virtual Mesh3D<T> PointCloudToMeshPoisson(Tensor<T> pointCloud)
        => throw NoSurfaceFrom(SurfaceReconstructionMethod.Poisson);

    /// <summary>
    /// Converts a point cloud to a mesh with the ball pivoting algorithm. Not implemented yet.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, unless a derived class implements it.</exception>
    protected virtual Mesh3D<T> PointCloudToMeshBallPivoting(Tensor<T> pointCloud)
        => throw NoSurfaceFrom(SurfaceReconstructionMethod.BallPivoting);

    /// <summary>
    /// Converts a point cloud to a mesh with marching cubes on a voxel grid. Not implemented yet.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, unless a derived class implements it.</exception>
    protected virtual Mesh3D<T> PointCloudToMeshMarchingCubes(Tensor<T> pointCloud)
        => throw NoSurfaceFrom(SurfaceReconstructionMethod.MarchingCubes);

    /// <summary>
    /// Converts a point cloud to a mesh with alpha shapes. Not implemented yet.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, unless a derived class implements it.</exception>
    protected virtual Mesh3D<T> PointCloudToMeshAlphaShape(Tensor<T> pointCloud)
        => throw NoSurfaceFrom(SurfaceReconstructionMethod.AlphaShape);

    private NotSupportedException NoSurfaceFrom(SurfaceReconstructionMethod method) => new(
        $"{GetType().Name.Split('`')[0]} can't turn a point cloud into a mesh. Not implemented: {method} surface reconstruction. " +
        "Use ShapEModel.GenerateMesh or ShapEModel.ImageTo3D instead, which extract the surface of a shape directly.");

    /// <summary>
    /// Creates a simple triangulated mesh from point cloud using nearest neighbors.
    /// </summary>
    protected virtual Mesh3D<T> CreateSimpleMeshFromPoints(Tensor<T> pointCloud)
    {
        var pointShape = pointCloud._shape;
        var numPoints = pointShape[1];
        var pointSpan = pointCloud.AsSpan();

        // Create vertices tensor
        var vertices = new Tensor<T>(new[] { numPoints, 3 });
        var vertexSpan = vertices.AsWritableSpan();

        for (int i = 0; i < numPoints * 3; i++)
        {
            vertexSpan[i] = pointSpan[i];
        }

        // Create simple triangulation (placeholder - connects nearby points)
        var faceList = new List<(int, int, int)>();
        var gridSize = (int)Math.Ceiling(Math.Pow(numPoints, 1.0 / 3.0));

        // Simple grid-based triangulation for demonstration
        for (int i = 0; i < numPoints - gridSize - 1; i++)
        {
            if ((i + 1) % gridSize != 0)
            {
                faceList.Add((i, i + 1, i + gridSize));
                faceList.Add((i + 1, i + gridSize + 1, i + gridSize));
            }
        }

        var faces = new int[faceList.Count, 3];
        for (int i = 0; i < faceList.Count; i++)
        {
            faces[i, 0] = faceList[i].Item1;
            faces[i, 1] = faceList[i].Item2;
            faces[i, 2] = faceList[i].Item3;
        }

        return new Mesh3D<T>(vertices, faces);
    }

    #endregion
}
