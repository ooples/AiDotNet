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

namespace AiDotNet.Diffusion.Video;

/// <summary>
/// Stable Video Diffusion (SVD) model for image-to-video generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Stable Video Diffusion generates short video clips from a single input image.
/// It extends the Stable Diffusion architecture with temporal awareness, using
/// a 3D U-Net for noise prediction and a temporal VAE for encoding/decoding.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of SVD as "making a picture come to life."
/// You give it a single image, and it generates a short video showing
/// how that scene might animate:
///
/// Example workflow:
/// 1. Input: Photo of a waterfall
/// 2. SVD analyzes the scene and understands what should move
/// 3. Output: 4-second video showing water flowing, mist rising
///
/// Key features:
/// - Image-to-video: Primary use case, animate still images
/// - Motion control: Adjust how much motion to add (motion bucket)
/// - Configurable length: Generate different numbers of frames
/// - High quality: Based on Stable Diffusion's proven architecture
///
/// Compared to text-to-video:
/// - More predictable results (scene is defined by input image)
/// - Better quality (less ambiguity than text prompts)
/// - Faster generation (can use fewer denoising steps)
/// </para>
/// <para>
/// Technical specifications:
/// - Default resolution: 576x1024 or 1024x576
/// - Default frames: 25 frames at 7 FPS (~3.5 seconds)
/// - Motion bucket ID: 1-255 (127 = moderate motion)
/// - Noise augmentation: 0.02 default for conditioning image
/// - Latent space: 4 channels, 8x spatial downsampling
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Stable Video Diffusion model
/// var svd = new StableVideoDiffusion&lt;float&gt;();
///
/// // Load your image (batch=1, channels=3, height=576, width=1024)
/// var inputImage = ImageHelper&lt;float&gt;.LoadImage("landscape.jpg");
///
/// // Generate video with default settings
/// var video = svd.GenerateFromImage(inputImage);
///
/// // Generate with custom motion (more movement)
/// var dynamicVideo = svd.GenerateFromImage(
///     inputImage,
///     numFrames: 25,
///     fps: 7,
///     motionBucketId: 200,  // Higher = more motion
///     numInferenceSteps: 25,
///     seed: 42);
///
/// // Output shape: [1, 25, 3, 576, 1024] (batch, frames, channels, height, width)
/// // dynamicVideo is the result tensor — write it out with your own encoder.
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets", "https://arxiv.org/abs/2311.15127", Year = 2023, Authors = "Blattmann et al.")]
public partial class StableVideoDiffusion<T> : VideoDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_videoUNet);
        RegisterParameterComponent(_temporalVAE);
    }

    /// <summary>
    /// Default width for SVD generation.
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default height for SVD generation.
    /// </summary>
    public const int DefaultHeight = 576;

    /// <summary>
    /// Standard SVD latent channels.
    /// </summary>
    private const int SVD_LATENT_CHANNELS = 4;

    /// <summary>
    /// Standard SVD latent scale factor.
    /// </summary>
    private const double SVD_LATENT_SCALE = 0.18215;

    /// <summary>
    /// Default noise augmentation strength for conditioning image.
    /// </summary>
    private const double DEFAULT_NOISE_AUG_STRENGTH = 0.02;

    /// <summary>
    /// The VideoUNet noise predictor.
    /// </summary>
    private readonly VideoUNetPredictor<T> _videoUNet;

    /// <summary>
    /// Noise augmentation strength for micro-conditioning.
    /// </summary>
    private readonly double _noiseAugmentStrength;

    /// <summary>
    /// The temporal VAE for video encoding/decoding.
    /// </summary>
    private readonly TemporalVAE<T> _temporalVAE;

    /// <summary>
    /// Optional conditioning module for text guidance.
    /// </summary>
    private readonly IConditioningModule<T>? _conditioner;

    /// <summary>
    /// Gets the noise predictor used by this model.
    /// </summary>
    public override INoisePredictor<T> NoisePredictor => _videoUNet;

    /// <summary>
    /// Gets the VAE used by this model for image encoding.
    /// </summary>
    /// <remarks>
    /// Returns the temporal VAE for both single image and video operations.
    /// The temporal VAE can handle both 4D (image) and 5D (video) tensors.
    /// </remarks>
    public override IVAEModel<T> VAE => _temporalVAE;

    /// <summary>
    /// Gets the temporal VAE specifically for video operations.
    /// </summary>
    public override IVAEModel<T>? TemporalVAE => _temporalVAE;

    /// <summary>
    /// Gets the conditioning module if available.
    /// </summary>
    /// <remarks>
    /// SVD primarily uses image conditioning rather than text conditioning.
    /// The conditioner is optional and typically used for additional guidance.
    /// </remarks>
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <summary>
    /// Gets the number of latent channels (4 for SVD).
    /// </summary>
    public override int LatentChannels => SVD_LATENT_CHANNELS;

    /// <summary>
    /// Gets whether this model supports image-to-video generation.
    /// </summary>
    /// <remarks>
    /// Always true for SVD - this is the primary use case.
    /// </remarks>
    public override bool SupportsImageToVideo => true;

    /// <summary>
    /// Gets whether this model supports text-to-video generation.
    /// </summary>
    /// <remarks>
    /// Returns true only if a conditioning module is provided.
    /// SVD's primary mode is image-to-video, but text guidance can be added.
    /// </remarks>
    public override bool SupportsTextToVideo => _conditioner != null;

    /// <summary>
    /// Gets whether this model supports video-to-video transformation.
    /// </summary>
    /// <remarks>
    /// Partially supported through the VideoToVideo method inherited from base class.
    /// </remarks>
    public override bool SupportsVideoToVideo => _conditioner != null;

    /// <summary>
    /// Gets the video U-Net predictor with image conditioning support.
    /// </summary>
    public VideoUNetPredictor<T> VideoUNet => _videoUNet;

    /// <summary>
    /// Initializes a new instance of StableVideoDiffusion with default parameters.
    /// </summary>
    /// <remarks>
    /// Creates an SVD model with standard parameters:
    /// - 25 frames at 7 FPS
    /// - 320 base channels
    /// - DDPM scheduler with 1000 training steps
    /// - Image conditioning enabled
    /// </remarks>
    /// <summary>
    /// Initializes a new instance of StableVideoDiffusion with full customization support.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler. Defaults to DDPM with 1000 steps.</param>
    /// <param name="videoUNet">Optional custom VideoUNet predictor.</param>
    /// <param name="temporalVAE">Optional custom temporal VAE.</param>
    /// <param name="conditioner">Optional conditioning module for text guidance.</param>
    /// <param name="defaultNumFrames">Default number of frames to generate.</param>
    /// <param name="defaultFPS">Default frames per second.</param>
    public StableVideoDiffusion(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        VideoUNetPredictor<T>? videoUNet = null,
        TemporalVAE<T>? temporalVAE = null,
        IConditioningModule<T>? conditioner = null,
        int defaultNumFrames = 25,
        int defaultFPS = 7,
        double noiseAugmentStrength = DEFAULT_NOISE_AUG_STRENGTH)
        : base(options, scheduler ?? CreateDefaultScheduler(), defaultNumFrames, defaultFPS, architecture)
    {
        // Create default VideoUNet if not provided
        _videoUNet = videoUNet ?? CreateDefaultVideoUNet();

        // Create default TemporalVAE if not provided
        _temporalVAE = temporalVAE ?? CreateDefaultTemporalVAE();

        // Store optional conditioner
        _conditioner = conditioner;

        // Store noise augment strength for micro-conditioning
        _noiseAugmentStrength = noiseAugmentStrength;
    }

    /// <summary>
    /// Creates SVD's scheduler: stabilityai/stable-video-diffusion-img2vid-xt scheduler_config.json.
    /// </summary>
    /// <remarks>
    /// EulerDiscreteScheduler with scaled_linear betas 0.00085 to 0.012, v_prediction, timestep_spacing "leading" with
    /// steps_offset 1, use_karras_sigmas with sigma_min 0.002 and sigma_max 700, and timestep_type "continuous" (the
    /// UNet embeds 0.25 ln sigma).
    /// </remarks>
    internal static EulerDiscreteScheduler<T> CreateDefaultScheduler()
    {
        var sd = SchedulerConfig<T>.CreateStableDiffusion();
        var config = new SchedulerConfig<T>(
            trainTimesteps: sd.TrainTimesteps,
            betaStart: sd.BetaStart,
            betaEnd: sd.BetaEnd,
            betaSchedule: sd.BetaSchedule,
            clipSample: false,
            predictionType: DiffusionPredictionType.VPrediction)
        {
            TimestepSpacing = TimestepSpacing.Leading,
            StepsOffset = 1,
        };
        return new EulerDiscreteScheduler<T>(config, useKarrasSigmas: true, sigmaMin: 0.002, sigmaMax: 700.0, continuousTimesteps: true);
    }

    /// <summary>
    /// Creates the default VideoUNet predictor for SVD.
    /// </summary>
    private VideoUNetPredictor<T> CreateDefaultVideoUNet()
    {
        // Standard SVD architecture parameters
        return new VideoUNetPredictor<T>(
            inputChannels: SVD_LATENT_CHANNELS,
            outputChannels: SVD_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 1024,
            numHeads: PredictorSize.NumHeads ?? 8,
            numTemporalLayers: PredictorSize.NumTemporalLayers ?? 1,
            supportsImageConditioning: true);
    }

    /// <summary>
    /// Creates the default TemporalVAE for SVD.
    /// </summary>
    private TemporalVAE<T> CreateDefaultTemporalVAE()
    {
        // Standard SVD VAE parameters
        // Note: downsampleFactor is calculated internally from channelMultipliers
        return new TemporalVAE<T>(
            inputChannels: 3,
            latentChannels: SVD_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },  // Results in downsample factor of 8
            numTemporalLayers: VaeSize.NumTemporalLayers ?? 1,
            temporalKernelSize: 3,
            causalMode: false,
            latentScaleFactor: SVD_LATENT_SCALE);
    }

    /// <summary>
    /// Generates a video from an input image using image-to-video diffusion.
    /// </summary>
    /// <param name="inputImage">
    /// The conditioning image tensor [batch, channels, height, width].
    /// Should be normalized to [-1, 1] range.
    /// </param>
    /// <param name="numFrames">
    /// Number of frames to generate. Default: 25. Any length works with the same weights: the 3D U-Net's temporal
    /// layers are (3, 1, 1) convolutions and attention over the frame axis, as in diffusers'
    /// <c>StableVideoDiffusionPipeline</c>, which defaults to the U-Net's training length (14 or 25) but accepts others.
    /// </param>
    /// <param name="fps">Frames per second. Default: 7.</param>
    /// <param name="numInferenceSteps">Number of denoising steps. Default: 25.</param>
    /// <param name="motionBucketId">
    /// Motion intensity control (1-255). Higher values = more motion.
    /// Default: 127 (moderate motion).
    /// </param>
    /// <param name="noiseAugStrength">
    /// Noise augmentation for conditioning image.
    /// Higher values encourage more deviation from input. Default: 0.02.
    /// </param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <returns>
    /// Generated video tensor [batch, numFrames, channels, height, width].
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method generates a video sequence from a single input image.
    /// The first frame will closely match the input image, while subsequent
    /// frames show natural motion based on the scene content.
    /// </para>
    /// <para>
    /// Tips for best results:
    /// - Use high-quality, sharp input images
    /// - Adjust motion bucket for scene type (lower for static scenes, higher for action)
    /// - Use more inference steps for higher quality (25-50 steps)
    /// - Lower noise augmentation keeps output closer to input
    /// </para>
    /// </remarks>
    public override Tensor<T> GenerateFromImage(
        Tensor<T> inputImage,
        int? numFrames = null,
        int? fps = null,
        int numInferenceSteps = 25,
        int? motionBucketId = null,
        double noiseAugStrength = 0.02,
        int? seed = null)
    {
        var effectiveNumFrames = numFrames ?? DefaultNumFrames;
        var effectiveFPS = fps ?? DefaultFPS;
        var effectiveMotionBucket = motionBucketId ?? MotionBucketId;

        // Get image dimensions
        var imageShape = inputImage._shape;
        var height = imageShape[2];
        var width = imageShape[3];

        // Encode conditioning image with noise augmentation
        var imageEmbedding = EncodeConditioningImage(inputImage, noiseAugStrength, seed);

        // Create motion embedding
        var motionEmbedding = CreateMotionEmbedding(effectiveMotionBucket, effectiveFPS);

        // Video latents are [batch, frames, channels, height, width] like every latent of this class;
        // PredictVideoNoise and DecodeVideoLatents convert to the channels-first layout of the 3D UNet and VAE.
        var latentHeight = height / _temporalVAE.DownsampleFactor;
        var latentWidth = width / _temporalVAE.DownsampleFactor;
        var videoLatentShape = new[] { 1, GetLatentFrameCount(effectiveNumFrames), LatentChannels, latentHeight, latentWidth };

        // Generate initial noise for all frames
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        // Set up scheduler
        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            var modelInput = ScaleModelInputForStep(latents, timestep);
            // Predict noise using VideoUNet with image conditioning
            var noisePrediction = PredictVideoNoise(
                modelInput,
                timestep,
                imageEmbedding,
                motionEmbedding);

            // Scheduler step for video modelInput
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        // Decode video latents to frames using temporal VAE
        return DecodeVideoLatents(latents);
    }

    /// <summary>
    /// Predicts noise for video frames conditioned on image and motion.
    /// </summary>
    /// <param name="latents">Current video latents [batch, frames, channels, height, width].</param>
    /// <param name="timestep">Current diffusion timestep.</param>
    /// <param name="imageEmbedding">Encoded conditioning image.</param>
    /// <param name="motionEmbedding">Motion embedding for motion intensity control.</param>
    /// <returns>Predicted noise tensor with same shape as latents.</returns>
    /// <remarks>
    /// This method uses the VideoUNet with image conditioning to predict
    /// noise for all frames simultaneously. The image embedding provides
    /// scene context while motion embedding controls animation intensity.
    /// </remarks>
    protected override Tensor<T> PredictVideoNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> motionEmbedding)
    {
        // SVD uses the VideoUNet with image conditioning
        // The image embedding is used as cross-attention context
        // Motion embedding is combined with time embedding internally

        // For SVD, we predict noise for all frames at once using the 3D U-Net, which convolves
        // [batch, channels, frames, height, width]; the result goes back to this class's frames-first layout.
        return SwapFrameAndChannelAxes(_videoUNet.PredictNoiseWithImageCondition(
            SwapFrameAndChannelAxes(latents),
            timestep,
            imageEmbedding,
            textConditioning: null));
    }

    /// <summary>
    /// Encodes a conditioning image with SVD-specific processing.
    /// </summary>
    /// <param name="image">The input image tensor.</param>
    /// <param name="noiseAugStrength">Noise augmentation strength.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Encoded image embedding for conditioning.</returns>
    protected override Tensor<T> EncodeConditioningImage(Tensor<T> image, double noiseAugStrength, int? seed)
    {
        // Add noise augmentation to encourage motion
        Tensor<T> augmentedImage;
        if (noiseAugStrength > 0)
        {
            var rng = CreateInferenceRng(seed);
            var noise = DiffusionNoiseHelper<T>.SampleGaussian(image._shape, rng);
            var scaledNoise = DiffusionNoiseHelper<T>.ScaleNoise(noise, noiseAugStrength);

            augmentedImage = Engine.TensorAdd(image, scaledNoise);
        }
        else
        {
            augmentedImage = image;
        }

        // Encode the image to latent space
        return _temporalVAE.Encode(augmentedImage, sampleMode: false);
    }

    /// <summary>
    /// Creates SVD-specific motion embedding.
    /// </summary>
    /// <param name="motionBucketId">Motion intensity (1-255).</param>
    /// <param name="fps">Frames per second.</param>
    /// <returns>Motion embedding tensor.</returns>
    protected override Tensor<T> CreateMotionEmbedding(int motionBucketId, int fps)
    {
        // SVD uses micro-conditioning with add_time_ids:
        // [fps-1, motion_bucket_id, noise_aug_strength] as separate raw values
        // that are concatenated and projected through learned embedding layers

        // Standard SVD embedding dimensions:
        // - Each conditioning value is embedded into 256 dimensions
        // - Total: 3 values x 256 = 768 (or fewer depending on model config)
        var additionTimeEmbedDim = 256;
        var numConditioningValues = 3; // fps, motion_bucket_id, noise_aug_strength
        var totalEmbeddingDim = additionTimeEmbedDim * numConditioningValues;

        // Create add_time_ids: [fps-1, motion_bucket_id, noise_aug_strength]
        // SVD was trained with fps-1 as per diffusers implementation
        double fpsMinus1 = fps - 1;
        double motionBucket = motionBucketId;
        double noiseAugStrength = _noiseAugmentStrength; // Use configured noise aug strength

        // Each value is projected using sinusoidal timestep embedding (similar to diffusion timestep)
        // then concatenated. This follows the SVD UNet's addition_embed_type architecture
        var embedding = Engine.TensorConcatenate(new[]
        {
            ProjectConditioningValue(fpsMinus1, additionTimeEmbedDim),
            ProjectConditioningValue(motionBucket, additionTimeEmbedDim),
            ProjectConditioningValue(noiseAugStrength, additionTimeEmbedDim)
        }, 0);

        return embedding.Reshape(new[] { 1, totalEmbeddingDim });
    }

    /// <summary>
    /// Projects a single conditioning value into an embedding using sinusoidal timestep projection.
    /// </summary>
    /// <param name="value">The conditioning value.</param>
    /// <param name="embedDim">Embedding dimension for this value.</param>
    /// <returns>
    /// [cos(value * f_i), sin(value * f_i)] with f_i = exp(-i * ln(10000) / (embedDim / 2)), zero-padded to an odd
    /// <paramref name="embedDim"/>: diffusers' <c>Timesteps(addition_time_embed_dim, flip_sin_to_cos=True,
    /// downscale_freq_shift=0)</c> that SVD's <c>add_time_proj</c> applies to each add_time_id.
    /// </returns>
    /// <remarks>
    /// The phases reach the motion bucket id (up to 255), so they are formed in double and only the features are
    /// converted to T, as diffusers computes this projection in float32 whatever the model dtype.
    /// </remarks>
    internal static Tensor<T> ProjectConditioningValue(double value, int embedDim)
    {
        var engine = AiDotNetEngine.Current;
        int halfDim = embedDim / 2;
        double exponentStep = -Math.Log(10000.0) / halfDim;

        var frequencies = engine.TensorExp(engine.TensorArange<double>(0.0, (halfDim - 0.5) * exponentStep, exponentStep));
        var phase = engine.TensorMultiplyScalar(frequencies, value);
        var pieces = new List<Tensor<double>> { engine.TensorCos(phase), engine.TensorSin(phase) };
        if (embedDim > 2 * halfDim)
            pieces.Add(new Tensor<double>(new[] { embedDim - 2 * halfDim }));
        return engine.TensorConcatenate(pieces.ToArray(), 0).Cast<T>();
    }

    /// <summary>
    /// Generates video with explicit first frame control.
    /// </summary>
    /// <param name="firstFrame">The exact first frame to use.</param>
    /// <param name="numFrames">Number of frames to generate.</param>
    /// <param name="motionBucketId">Motion intensity (1-255).</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Generated video with specified first frame.</returns>
    /// <remarks>
    /// This method ensures the first frame exactly matches the input,
    /// while subsequent frames are generated through diffusion.
    /// Useful when you want precise control over the starting frame.
    /// </remarks>
    public Tensor<T> GenerateWithFirstFrame(
        Tensor<T> firstFrame,
        int numFrames = 25,
        int motionBucketId = 127,
        int numInferenceSteps = 25,
        int? seed = null)
    {
        // Generate video from image
        var video = GenerateFromImage(
            firstFrame,
            numFrames: numFrames,
            motionBucketId: motionBucketId,
            numInferenceSteps: numInferenceSteps,
            noiseAugStrength: 0.0, // No noise aug for exact first frame
            seed: seed);

        // Replace first frame with exact input
        var videoShape = video._shape;
        var channels = videoShape[2];
        var height = videoShape[3];
        var width = videoShape[4];
        var frameSize = channels * height * width;

        var videoSpan = video.AsWritableSpan();
        var firstFrameSpan = firstFrame.AsSpan();

        for (int i = 0; i < frameSize; i++)
        {
            videoSpan[i] = firstFrameSpan[i];
        }

        return video;
    }

    /// <summary>
    /// Generates video with motion guidance from a secondary image.
    /// </summary>
    /// <param name="startImage">The starting image for the video.</param>
    /// <param name="endImage">Target image suggesting where motion should lead.</param>
    /// <param name="numFrames">Number of frames to generate.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Generated video transitioning from start to end image.</returns>
    /// <remarks>
    /// Uses the latent space interpolation technique to guide the video
    /// generation toward the target end image. Not exact morphing, but
    /// provides directional guidance for the motion.
    /// </remarks>
    public Tensor<T> GenerateWithEndImageGuidance(
        Tensor<T> startImage,
        Tensor<T> endImage,
        int numFrames = 25,
        int numInferenceSteps = 25,
        int? seed = null)
    {
        if (startImage is null) throw new ArgumentNullException(nameof(startImage));
        if (endImage is null) throw new ArgumentNullException(nameof(endImage));
        if (!startImage._shape.SequenceEqual(endImage._shape))
            throw new ArgumentException(
                $"The end image [{string.Join(", ", endImage._shape)}] must have the start image's shape " +
                $"[{string.Join(", ", startImage._shape)}]: the video interpolates between their latents.",
                nameof(endImage));

        // Encode both images
        var startLatent = EncodeToLatent(startImage, sampleMode: false);
        var endLatent = EncodeToLatent(endImage, sampleMode: false);

        // Get dimensions
        var imageShape = startImage._shape;
        var height = imageShape[2];
        var width = imageShape[3];
        var latentHeight = height / _temporalVAE.DownsampleFactor;
        var latentWidth = width / _temporalVAE.DownsampleFactor;

        // Create initial video latents with interpolation guidance
        var videoLatentShape = new[] { 1, GetLatentFrameCount(numFrames), LatentChannels, latentHeight, latentWidth };
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        // Create image embedding from start image
        var imageEmbedding = EncodeConditioningImage(startImage, 0.02, seed);
        var motionEmbedding = CreateMotionEmbedding(MotionBucketId, DefaultFPS);

        // Set up scheduler
        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        // Denoising with end-image guidance blending
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            var modelInput = ScaleModelInputForStep(latents, timestep);
            // Predict noise
            var noisePrediction = PredictVideoNoise(modelInput, timestep, imageEmbedding, motionEmbedding);

            // Scheduler step
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);

            // Blend toward end image latent for later frames (soft guidance)
            latents = ApplyEndImageGuidance(latents, startLatent, endLatent, timestep);
        }

        return DecodeVideoLatents(latents);
    }

    /// <summary>
    /// Applies soft guidance toward end image in latent space.
    /// </summary>
    /// <remarks>
    /// Frame f of F is pulled toward the start/end interpolation (1 - p) * start + p * end with
    /// p = f / (F - 1) (p = 0 for a single frame) by weight 0.1 * (timestep / 1000) * p. Every batch item is
    /// guided, by its own start/end latent when one is given per item and by the first one otherwise.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The start or end latent is not [batch, channels, height, width] with the video's channels and size; the
    /// guidance would otherwise be skipped silently and the end image ignored.
    /// </exception>
    internal static Tensor<T> ApplyEndImageGuidance(
        Tensor<T> latents,
        Tensor<T> startLatent,
        Tensor<T> endLatent,
        int timestep)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        // Video latent shape: [batch, frames, channels, height, width]; start/end: [batch, channels, height, width].
        var shape = latents._shape;
        var startShape = startLatent._shape;
        var endShape = endLatent._shape;
        bool dimensionsMatch = startShape.Length == 4 && endShape.Length == 4 &&
                               startShape[1] == shape[2] && startShape[2] == shape[3] && startShape[3] == shape[4] &&
                               endShape[1] == shape[2] && endShape[2] == shape[3] && endShape[3] == shape[4];

        if (!dimensionsMatch)
            throw new ArgumentException(
                $"The start [{string.Join(", ", startShape)}] and end [{string.Join(", ", endShape)}] latents must be " +
                $"[batch, {shape[2]}, {shape[3]}, {shape[4]}] to guide the [{string.Join(", ", shape)}] video latents.",
                nameof(endLatent));

        int frames = shape[1];
        if (frames == 0)
            return latents;

        // Guidance strength decreases as we progress through denoising
        var baseGuidanceStrength = 0.1 * (timestep / 1000.0); // Stronger guidance early

        // Frame progress determines blend toward end
        var progress = frames == 1
            ? new Tensor<T>(new[] { 1 })
            : engine.TensorMultiplyScalar(engine.TensorArange<T>(0, frames, 1), ops.FromDouble(1.0 / (frames - 1)));
        var frameProgress = engine.TensorBroadcastTo(progress.Reshape(new[] { 1, frames, 1, 1, 1 }), shape);

        var start = BroadcastOverFrames(startLatent, shape);
        var target = engine.TensorAdd(start,
            engine.TensorMultiply(frameProgress, engine.TensorSubtract(BroadcastOverFrames(endLatent, shape), start)));

        // Soft blend with predicted latent: (1 - w) * x + w * target = x + w * (target - x).
        var weight = engine.TensorMultiplyScalar(frameProgress, ops.FromDouble(baseGuidanceStrength));
        return engine.TensorAdd(latents, engine.TensorMultiply(weight, engine.TensorSubtract(target, latents)));
    }

    /// <summary>
    /// Broadcasts a [batch, channels, height, width] latent over the frame axis of <paramref name="videoShape"/>,
    /// using the first item when the batch sizes differ.
    /// </summary>
    private static Tensor<T> BroadcastOverFrames(Tensor<T> imageLatent, int[] videoShape)
    {
        var engine = AiDotNetEngine.Current;
        var source = imageLatent._shape[0] == videoShape[0] ? imageLatent : engine.TensorNarrow(imageLatent, 0, 0, 1);
        var s = source._shape;
        return engine.TensorBroadcastTo(source.Reshape(new[] { s[0], 1, s[1], s[2], s[3] }), videoShape);
    }

    /// <summary>
    /// Gets the recommended resolution for SVD generation.
    /// </summary>
    /// <param name="aspectRatio">Desired aspect ratio (width/height).</param>
    /// <returns>Tuple of (width, height) optimized for SVD.</returns>
    /// <remarks>
    /// SVD works best at specific resolutions. This method returns
    /// the closest supported resolution for the given aspect ratio.
    /// </remarks>
    public static (int width, int height) GetRecommendedResolution(double aspectRatio = 16.0 / 9.0)
    {
        // SVD supported resolutions
        var resolutions = new[]
        {
            (1024, 576),  // 16:9 landscape
            (576, 1024),  // 9:16 portrait
            (768, 768),   // 1:1 square
            (1024, 768),  // 4:3 landscape
            (768, 1024),  // 3:4 portrait
        };

        // Find closest match
        var bestMatch = resolutions[0];
        var bestDiff = double.MaxValue;

        foreach (var res in resolutions)
        {
            var resAspect = (double)res.Item1 / res.Item2;
            var diff = Math.Abs(resAspect - aspectRatio);
            if (diff < bestDiff)
            {
                bestDiff = diff;
                bestMatch = res;
            }
        }

        return bestMatch;
    }

    #region IParameterizable Implementation





    #endregion

    #region ICloneable Implementation

    #endregion
}
