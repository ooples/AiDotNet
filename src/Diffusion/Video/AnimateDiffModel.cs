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

namespace AiDotNet.Diffusion.Video;

/// <summary>
/// AnimateDiff model for text-to-video and image-to-video generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>Not yet verified, and not the published network yet:</b> the motion modules are not implemented. The image network
/// reads each frame on its own, and fixed weights and smoothing over the frames stand in for them.
/// </para>
/// <para>
/// AnimateDiff extends Stable Diffusion with motion modules that enable temporal consistency
/// in video generation. Unlike SVD which is trained end-to-end for video, AnimateDiff adds
/// motion modules to existing text-to-image models, making it highly flexible.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of AnimateDiff as "teaching an image generator to make videos."
///
/// How it works:
/// 1. Start with a text-to-image model (like Stable Diffusion)
/// 2. Add special "motion modules" between the layers
/// 3. These modules learn how things move in videos
/// 4. The original image quality is preserved while adding motion
///
/// Key advantages:
/// - Works with any Stable Diffusion model/checkpoint
/// - Can use existing LoRAs, ControlNets, etc.
/// - Flexible: text-to-video, image-to-video, or both
/// - Lower training requirements than full video models
///
/// Example use cases:
/// - Generate a short animation from a text prompt
/// - Animate a still image with natural motion
/// - Create consistent character animations
/// - Style transfer for videos using SD checkpoints
/// </para>
/// <para>
/// Architecture overview:
/// - Base: Standard Stable Diffusion U-Net
/// - Motion Modules: Temporal attention layers inserted after spatial attention
/// - VAE: Standard SD VAE (per-frame encoding/decoding)
/// - Optional: LoRA adapters for style customization
///
/// Supported modes:
/// - Text-to-Video: Generate video from text prompt
/// - Image-to-Video: Animate an input image with text guidance
/// - Video-to-Video: Style transfer or modify existing video
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create AnimateDiff with default motion modules
/// var animateDiff = new AnimateDiffModel&lt;float&gt;();
///
/// // Text-to-video generation
/// var video = animateDiff.GenerateFromText(
///     "A beautiful sunset over the ocean, waves gently rolling",
///     width: 512,
///     height: 512,
///     numFrames: 16,
///     numInferenceSteps: 25);
///
/// // Image-to-video with text guidance
/// var inputImage = ImageHelper&lt;float&gt;.LoadImage("beach.jpg");
/// var animatedVideo = animateDiff.GenerateFromImage(
///     inputImage,
///     numFrames: 16);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelTask(ModelTask.VideoToVideo)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning", "https://arxiv.org/abs/2307.04725", Year = 2023, Authors = "Guo et al.")]
public partial class AnimateDiffModel<T> : VideoDiffusionModelBase<T>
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

    /// <summary>
    /// Default AnimateDiff width (SD compatible).
    /// </summary>
    /// <remarks>512 pixels matches the standard Stable Diffusion 1.5 resolution.</remarks>
    public const int DefaultWidth = 512;

    /// <summary>
    /// Default AnimateDiff height (SD compatible).
    /// </summary>
    /// <remarks>512 pixels matches the standard Stable Diffusion 1.5 resolution.</remarks>
    public const int DefaultHeight = 512;

    /// <summary>
    /// Standard AnimateDiff latent channels.
    /// </summary>
    /// <remarks>4 latent channels match the SD 1.5 VAE architecture.</remarks>
    private const int ANIMATEDIFF_LATENT_CHANNELS = 4;

    /// <summary>
    /// Standard latent scale factor.
    /// </summary>
    /// <remarks>0.18215 is the SD 1.5 VAE scaling factor ensuring unit variance in latent space.</remarks>
    private const double LATENT_SCALE = 0.18215;

    #endregion

    #region Fields

    /// <summary>
    /// The U-Net noise predictor with motion modules.
    /// </summary>
    private UNetNoisePredictor<T> _unet;

    /// <summary>
    /// The motion module weights/state.
    /// </summary>
    private readonly MotionModuleConfig _motionConfig;

    /// <summary>
    /// The standard VAE for frame encoding/decoding.
    /// </summary>
    private StandardVAE<T> _vae;

    /// <summary>
    /// Optional conditioning module for text guidance.
    /// </summary>
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <summary>
    /// Gets the noise predictor.
    /// </summary>
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <summary>
    /// Gets the VAE for frame encoding/decoding.
    /// </summary>
    public override IVAEModel<T> VAE => _vae;

    /// <summary>
    /// Gets the conditioning module.
    /// </summary>
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <summary>
    /// Gets the number of latent channels.
    /// </summary>
    public override int LatentChannels => ANIMATEDIFF_LATENT_CHANNELS;

    /// <summary>
    /// Gets whether image-to-video is supported.
    /// </summary>
    /// <remarks>
    /// AnimateDiff supports animating still images when a conditioner is available.
    /// </remarks>
    public override bool SupportsImageToVideo => _conditioner != null;

    /// <summary>
    /// Gets whether text-to-video is supported.
    /// </summary>
    /// <remarks>
    /// AnimateDiff's primary mode is text-to-video.
    /// </remarks>
    public override bool SupportsTextToVideo => _conditioner != null;

    /// <summary>
    /// Gets whether video-to-video is supported.
    /// </summary>
    public override bool SupportsVideoToVideo => _conditioner != null;

    /// <summary>
    /// Gets the motion module configuration.
    /// </summary>
    public MotionModuleConfig MotionConfig => _motionConfig;

    /// <summary>
    /// Gets or sets the context length for temporal attention.
    /// </summary>
    /// <remarks>
    /// Controls how many frames are processed together in the motion modules.
    /// Larger values provide better temporal consistency but require more memory.
    /// </remarks>
    public int ContextLength { get; set; } = 16;

    /// <summary>
    /// Gets or sets the context overlap for sliding window generation.
    /// </summary>
    /// <remarks>
    /// When generating more frames than ContextLength, this controls
    /// the overlap between windows to maintain smooth transitions.
    /// </remarks>
    public int ContextOverlap { get; set; } = 4;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of AnimateDiffModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="unet">Optional custom U-Net noise predictor.</param>
    /// <param name="vae">Optional custom VAE.</param>
    /// <param name="conditioner">Optional conditioning module for text guidance.</param>
    /// <param name="motionConfig">Optional motion module configuration.</param>
    /// <param name="defaultNumFrames">Default number of frames to generate.</param>
    /// <param name="defaultFPS">Default frames per second.</param>
    public AnimateDiffModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        MotionModuleConfig? motionConfig = null,
        int defaultNumFrames = 16,
        int defaultFPS = 8)
        : base(
            options,
            // guoyww/AnimateDiff configs/training/v1/training.yaml and its inference configs: beta_schedule "linear"
            // from 0.00085 to 0.012 (linear in beta, not Stable Diffusion's scaled_linear), epsilon.
            scheduler ?? new DDIMScheduler<T>(new SchedulerConfig<T>(
                trainTimesteps: 1000,
                betaStart: MathHelper.GetNumericOperations<T>().FromDouble(0.00085),
                betaEnd: MathHelper.GetNumericOperations<T>().FromDouble(0.012),
                betaSchedule: BetaSchedule.Linear,
                clipSample: false,
                predictionType: DiffusionPredictionType.Epsilon)),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _motionConfig = motionConfig ?? new MotionModuleConfig();
        _conditioner = conditioner;

        InitializeLayers(unet, vae);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the model layers, using provided components or creating defaults.
    /// </summary>
    [MemberNotNull(nameof(_unet), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? unet, StandardVAE<T>? vae)
    {
        _unet = unet ?? new UNetNoisePredictor<T>(
            inputChannels: ANIMATEDIFF_LATENT_CHANNELS,
            outputChannels: ANIMATEDIFF_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 768,
            architecture: Architecture,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: ANIMATEDIFF_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            latentScaleFactor: LATENT_SCALE,
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2);
    }

    #endregion

    #region Generation Methods

    /// <summary>
    /// Generates video from text using AnimateDiff.
    /// </summary>
    /// <param name="prompt">The text prompt describing the video.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Video width.</param>
    /// <param name="height">Video height.</param>
    /// <param name="numFrames">Number of frames to generate.</param>
    /// <param name="fps">Frames per second (for motion module).</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Generated video tensor [batch, numFrames, channels, height, width].</returns>
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int? numFrames = null,
        int? fps = null,
        int? numInferenceSteps = null,
        double guidanceScale = 7.5,
        int? seed = null)
    {
        int steps = InferenceSteps(numInferenceSteps);
        if (_conditioner == null)
            throw new InvalidOperationException("Text-to-video generation requires a conditioning module.");

        var effectiveNumFrames = numFrames ?? DefaultNumFrames;
        var useCFG = guidanceScale > 1.0 && NoisePredictor.SupportsCFG;

        // Encode text prompts
        var promptTokens = _conditioner.Tokenize(prompt);
        var promptEmbedding = _conditioner.EncodeText(promptTokens);

        Tensor<T>? negativeEmbedding = null;
        if (useCFG)
        {
            negativeEmbedding = !string.IsNullOrEmpty(negativePrompt)
                ? _conditioner.EncodeText(_conditioner.Tokenize(negativePrompt ?? string.Empty))
                : _conditioner.GetUnconditionalEmbedding(1);
        }

        // Calculate latent dimensions
        var latentHeight = height / _vae.DownsampleFactor;
        var latentWidth = width / _vae.DownsampleFactor;

        // Use context windowing for longer videos
        return effectiveNumFrames <= ContextLength
            ? GenerateVideoWindow(
                effectiveNumFrames,
                latentHeight,
                latentWidth,
                promptEmbedding,
                negativeEmbedding,
                guidanceScale,
                steps,
                seed)
            : GenerateWithSlidingWindow(
                effectiveNumFrames,
                latentHeight,
                latentWidth,
                promptEmbedding,
                negativeEmbedding,
                guidanceScale,
                steps,
                seed);
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Generates a single window of video frames.
    /// </summary>
    private Tensor<T> GenerateVideoWindow(
        int numFrames,
        int latentHeight,
        int latentWidth,
        Tensor<T> promptEmbedding,
        Tensor<T>? negativeEmbedding,
        double guidanceScale,
        int numInferenceSteps,
        int? seed)
    {
        var videoLatentShape = new[] { 1, numFrames, LatentChannels, latentHeight, latentWidth };
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            // Process all frames with motion-aware prediction
            var condPred = PredictWithMotionModules(modelInput, timestep, promptEmbedding);
            var noisePrediction = negativeEmbedding != null && guidanceScale > 1.0
                ? ApplyGuidanceVideo(
                    PredictWithMotionModules(modelInput, timestep, negativeEmbedding),
                    condPred, guidanceScale)
                : condPred;

            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        return DecodeVideoLatents(latents);
    }

    /// <summary>
    /// Generates video using sliding window approach for longer sequences.
    /// </summary>
    private Tensor<T> GenerateWithSlidingWindow(
        int totalFrames,
        int latentHeight,
        int latentWidth,
        Tensor<T> promptEmbedding,
        Tensor<T>? negativeEmbedding,
        double guidanceScale,
        int numInferenceSteps,
        int? seed)
    {
        var rng = CreateInferenceRng(seed);

        // Initialize latents for all frames
        var videoLatentShape = new[] { 1, totalFrames, LatentChannels, latentHeight, latentWidth };
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        // Calculate window positions
        var windowStride = ContextLength - ContextOverlap;
        var numWindows = (int)Math.Ceiling((double)(totalFrames - ContextOverlap) / windowStride);

        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            // Accumulator for blending overlapping predictions
            var accumulatedNoise = new Tensor<T>(videoLatentShape);
            var accumulatedWeights = new Tensor<T>(new[] { 1, totalFrames, 1, 1, 1 });

            for (int w = 0; w < numWindows; w++)
            {
                var startFrame = w * windowStride;
                var endFrame = Math.Min(startFrame + ContextLength, totalFrames);
                var windowSize = endFrame - startFrame;

                // Extract window latents
                var windowLatents = ExtractFrameWindow(modelInput, startFrame, windowSize);

                // Predict noise for this window
                var condPred = PredictWithMotionModules(windowLatents, timestep, promptEmbedding);
                var windowNoise = negativeEmbedding != null && guidanceScale > 1.0
                    ? ApplyGuidanceVideo(
                        PredictWithMotionModules(windowLatents, timestep, negativeEmbedding),
                        condPred, guidanceScale)
                    : condPred;

                // Blend window noise into accumulator with linear weights
                (accumulatedNoise, accumulatedWeights) =
                    BlendWindowNoise(accumulatedNoise, accumulatedWeights, windowNoise, startFrame, windowSize);
            }

            // Normalize accumulated noise by weights
            var noisePrediction = NormalizeAccumulatedNoise(accumulatedNoise, accumulatedWeights);

            // Scheduler step
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        return DecodeVideoLatents(latents);
    }

    /// <summary>
    /// Predicts noise using the U-Net with motion module awareness.
    /// </summary>
    private Tensor<T> PredictWithMotionModules(
        Tensor<T> latents,
        int timestep,
        Tensor<T>? textEmbedding)
    {
        var videoShape = latents._shape;
        var numFrames = videoShape[1];

        // AnimateDiff processes frames through the U-Net with motion modules
        // For each frame, we pass it through the spatial U-Net layers
        // and apply temporal attention in the motion modules

        // Process each frame through the U-Net
        // In a full implementation, motion modules would apply temporal attention
        // across frames. Here we use a simplified per-frame + blending approach.
        var frames = new Tensor<T>[numFrames];
        for (int f = 0; f < numFrames; f++)
        {
            // Frame f of every batch item: [batch, channels, height, width].
            var frameLatent = Engine.TensorSelect(latents, 1, f);
            var frameNoise = _unet.PredictNoise(frameLatent, timestep, textEmbedding);

            // Apply temporal smoothing from motion modules
            // This is a simplified version - full implementation would use temporal attention
            frames[f] = Engine.TensorMultiplyScalar(frameNoise, ApplyMotionModuleWeight(f, numFrames));
        }

        // Apply temporal smoothing across frames
        return ApplyTemporalSmoothing(Engine.TensorStack(frames, 1), numFrames);
    }

    /// <summary>
    /// Applies motion module temporal weighting.
    /// </summary>
    private T ApplyMotionModuleWeight(int frameIndex, int totalFrames)
    {
        // Use motion module configuration to compute temporal weight
        // This helps with temporal consistency at the edges
        if (totalFrames <= 1)
            return NumOps.One;

        var position = (double)frameIndex / (totalFrames - 1);

        // Cosine bell weighting - stronger in the middle
        var weight = 0.5 - 0.5 * Math.Cos(2 * Math.PI * position);

        // Scale based on motion module strength
        weight = 1.0 - _motionConfig.TemporalFalloff * (1.0 - weight);

        return NumOps.FromDouble(Math.Max(0.5, Math.Min(1.0, weight)));
    }

    /// <summary>
    /// Applies temporal smoothing across predicted noise.
    /// </summary>
    private Tensor<T> ApplyTemporalSmoothing(Tensor<T> noise, int numFrames)
    {
        if (numFrames <= 2 || _motionConfig.TemporalSmoothing <= 0)
            return noise;

        // Simple 1D temporal convolution on the interior frames, all read from the unmodified input:
        // x'[f] = (1 - s) * x[f] + s * 0.5 * (x[f - 1] + x[f + 1]); the first and last frames are kept.
        int interior = numFrames - 2;
        var previous = Engine.TensorNarrow(noise, 1, 0, interior);
        var current = Engine.TensorNarrow(noise, 1, 1, interior);
        var next = Engine.TensorNarrow(noise, 1, 2, interior);
        var smoothed = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(current, NumOps.FromDouble(1.0 - _motionConfig.TemporalSmoothing)),
            Engine.TensorMultiplyScalar(Engine.TensorAdd(previous, next), NumOps.FromDouble(0.5 * _motionConfig.TemporalSmoothing)));

        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorNarrow(noise, 1, 0, 1),
            smoothed,
            Engine.TensorNarrow(noise, 1, numFrames - 1, 1)
        }, 1);
    }

    /// <summary>
    /// Extracts a window of frames from video latents.
    /// </summary>
    private Tensor<T> ExtractFrameWindow(Tensor<T> latents, int startFrame, int windowSize)
    {
        var shape = latents._shape;
        var batchSize = shape[0];
        var channels = shape[2];
        var height = shape[3];
        var width = shape[4];
        var totalFrames = shape[1];
        var frameSize = channels * height * width;

        var windowShape = new[] { batchSize, windowSize, channels, height, width };
        var window = new Tensor<T>(windowShape);
        var windowSpan = window.AsWritableSpan();
        var latentSpan = latents.AsSpan();

        for (int b = 0; b < batchSize; b++)
        {
            for (int f = 0; f < windowSize; f++)
            {
                var srcFrame = startFrame + f;
                if (srcFrame >= totalFrames) break;

                var srcOffset = b * totalFrames * frameSize + srcFrame * frameSize;
                var dstOffset = b * windowSize * frameSize + f * frameSize;

                for (int i = 0; i < frameSize; i++)
                {
                    windowSpan[dstOffset + i] = latentSpan[srcOffset + i];
                }
            }
        }

        return window;
    }

    /// <summary>
    /// Blends window noise into the accumulator with linear weights.
    /// </summary>
    /// <remarks>
    /// Frame f of an n-frame window is weighted 1 - 0.5 * |f / (n - 1) - 0.5| (1 in the middle, 0.75 at the
    /// edges); a one-frame window sits at the middle and gets weight 1 rather than the 0 / 0 position.
    /// <paramref name="weights"/> holds one accumulated weight per frame, shaped [1, frames, 1, 1, 1].
    /// Only the window's frame range of both accumulators is updated, in place (the returned tensors are the
    /// ones passed in): padding each window to the full video made every denoising step quadratic in its length.
    /// </remarks>
    internal static (Tensor<T> Accumulated, Tensor<T> Weights) BlendWindowNoise(
        Tensor<T> accumulated,
        Tensor<T> weights,
        Tensor<T> windowNoise,
        int startFrame,
        int windowSize)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var shape = accumulated._shape;
        int totalFrames = shape[1];
        int frames = Math.Min(windowSize, totalFrames - startFrame);
        if (frames <= 0)
            return (accumulated, weights);

        var frameWeights = frames == 1
            ? Tensor<T>.CreateDefault(new[] { 1 }, ops.One)
            : engine.ScalarMinusTensor(ops.One, engine.TensorMultiplyScalar(
                engine.TensorAbs(engine.TensorSubtractScalar(
                    engine.TensorArange<T>(0, frames, 1), ops.FromDouble(0.5 * (frames - 1)))),
                ops.FromDouble(0.5 / (frames - 1))));
        frameWeights = frameWeights.Reshape(new[] { 1, frames, 1, 1, 1 });

        var window = engine.TensorNarrow(windowNoise, 1, 0, frames);
        var weighted = engine.TensorMultiply(window, engine.TensorBroadcastTo(frameWeights, window._shape));

        AddIntoFrames(accumulated, weighted, startFrame);
        AddIntoFrames(weights, frameWeights, startFrame);
        return (accumulated, weights);
    }

    /// <summary>
    /// Adds <paramref name="block"/> ([batch, n, ...]) into frames startFrame .. startFrame + n - 1 of
    /// <paramref name="target"/> ([batch, totalFrames, ...]) in place, touching only that frame range.
    /// </summary>
    private static void AddIntoFrames(Tensor<T> target, Tensor<T> block, int startFrame)
    {
        var engine = AiDotNetEngine.Current;
        var shape = target._shape;
        int batch = shape[0];
        int totalFrames = shape[1];
        int frames = block._shape[1];
        int frameSize = target.Length / (batch * totalFrames);
        var sum = engine.TensorAdd(engine.TensorNarrow(target, 1, startFrame, frames), block).ToArray();
        var destination = target.AsWritableSpan();
        for (int b = 0; b < batch; b++)
        {
            new ReadOnlySpan<T>(sum, b * frames * frameSize, frames * frameSize)
                .CopyTo(destination.Slice(((b * totalFrames) + startFrame) * frameSize, frames * frameSize));
        }
    }

    /// <summary>
    /// Normalizes accumulated noise by the per-frame accumulated weights; frames no window covered keep their
    /// (zero) accumulation.
    /// </summary>
    internal static Tensor<T> NormalizeAccumulatedNoise(Tensor<T> accumulated, Tensor<T> weights)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var fullWeights = engine.TensorBroadcastTo(weights, accumulated._shape);
        var uncovered = engine.ScalarMinusTensor(ops.One, engine.TensorGreaterThan(fullWeights, ops.Zero));
        return engine.TensorDivide(accumulated, engine.TensorAdd(fullWeights, uncovered));
    }

    /// <summary>
    /// Predicts video noise for image-to-video generation.
    /// </summary>
    protected override Tensor<T> PredictVideoNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> motionEmbedding)
    {
        // The image enters through the first latent frame, which GenerateFromImage writes in (and re-injects when
        // PreserveFirstFrame is set). The image latent is not a text embedding, so it is not handed to the U-Net's
        // cross-attention, whose context is the text encoder's width.
        return PredictWithMotionModules(latents, timestep, textEmbedding: null);
    }

    /// <summary>
    /// Generates video from an input image.
    /// </summary>
    public override Tensor<T> GenerateFromImage(
        Tensor<T> inputImage,
        int? numFrames = null,
        int? fps = null,
        int? numInferenceSteps = null,
        int? motionBucketId = null,
        double noiseAugStrength = 0.02,
        int? seed = null)
    {
        if (_conditioner == null)
            throw new InvalidOperationException("Image-to-video requires a conditioning module.");

        var effectiveNumFrames = numFrames ?? DefaultNumFrames;

        // Get image dimensions
        var imageShape = inputImage._shape;
        var height = imageShape[2];
        var width = imageShape[3];

        // Encode image as conditioning
        var imageLatent = EncodeToLatent(inputImage, sampleMode: false);

        // Create motion embedding based on motion bucket
        var effectiveMotionBucket = motionBucketId ?? MotionBucketId;
        var motionEmbed = CreateMotionEmbedding(effectiveMotionBucket, fps ?? DefaultFPS);

        // Calculate latent dimensions
        var latentHeight = height / _vae.DownsampleFactor;
        var latentWidth = width / _vae.DownsampleFactor;
        var videoLatentShape = new[] { 1, effectiveNumFrames, LatentChannels, latentHeight, latentWidth };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max (the image frame
        // below is clean, so it is inserted after the scaling)
        SetSchedulerTimesteps(InferenceSteps(numInferenceSteps, fallback: 25), videoLatentShape);
        latents = ScaleInitialNoise(latents);

        // Copy first frame from image latent (with noise aug)
        if (noiseAugStrength > 0)
        {
            var noise = DiffusionNoiseHelper<T>.SampleGaussian(imageLatent._shape, rng);
            var scaledNoise = DiffusionNoiseHelper<T>.ScaleNoise(noise, noiseAugStrength);
            var augLatent = AddTensors(imageLatent, scaledNoise);
            InsertFrameLatent(latents, augLatent, 0);
        }
        else
        {
            InsertFrameLatent(latents, imageLatent, 0);
        }

        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            var noisePrediction = PredictVideoNoise(modelInput, timestep, imageLatent, motionEmbed);
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);

            // Preserve first frame by re-injecting (optional, can be controlled)
            if (_motionConfig.PreserveFirstFrame)
            {
                InsertFrameLatent(latents, imageLatent, 0);
            }
        }

        return DecodeVideoLatents(latents);
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Decodes video latents to frames.
    /// </summary>
    protected override Tensor<T> DecodeVideoLatents(Tensor<T> latents)
    {
        // AnimateDiff uses per-frame VAE decoding
        var latentShape = latents._shape;
        var numFrames = latentShape[1];

        var frames = new Tensor<T>[numFrames];
        for (int f = 0; f < numFrames; f++)
        {
            var frameLatent = ExtractFrameLatent(latents, f);
            frames[f] = DecodeFromLatent(frameLatent);
        }

        return FramesToVideo(frames);
    }

    #endregion

    #region IParameterizable Implementation





    #endregion

    #region ICloneable Implementation

    #endregion
}

/// <summary>
/// Configuration for AnimateDiff motion modules.
/// </summary>
public class MotionModuleConfig
{
    /// <summary>
    /// Gets or sets the temporal smoothing strength (0-1).
    /// </summary>
    public double TemporalSmoothing { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the temporal falloff for edge frames.
    /// </summary>
    public double TemporalFalloff { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets whether to preserve the first frame in image-to-video.
    /// </summary>
    public bool PreserveFirstFrame { get; set; } = true;

    /// <summary>
    /// Gets or sets the motion module version.
    /// </summary>
    public string Version { get; set; } = "v2";

    /// <summary>
    /// Clones this configuration.
    /// </summary>
    public MotionModuleConfig Clone()
    {
        return new MotionModuleConfig
        {
            TemporalSmoothing = TemporalSmoothing,
            TemporalFalloff = TemporalFalloff,
            PreserveFirstFrame = PreserveFirstFrame,
            Version = Version
        };
    }
}
