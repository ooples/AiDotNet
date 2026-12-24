using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion;

/// <summary>
/// Base class for video diffusion models that generate temporal sequences.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class provides common functionality for all video diffusion models,
/// including image-to-video generation, text-to-video generation, video-to-video transformation,
/// and frame interpolation.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation for video generation models like Stable Video Diffusion
/// and AnimateDiff. It extends latent diffusion to handle the temporal dimension, generating
/// coherent video sequences where frames are consistent over time.
/// </para>
/// <para>
/// Key capabilities:
/// - Image-to-Video: Animate a still image
/// - Text-to-Video: Generate video from text description
/// - Video-to-Video: Transform existing video style/content
/// - Frame interpolation: Increase frame rate smoothly
/// </para>
/// </remarks>
public abstract partial class VideoDiffusionModelBase<T> : LatentDiffusionModelBase<T>, IVideoDiffusionModel<T>
{
    /// <summary>
    /// The motion bucket ID for controlling motion intensity.
    /// </summary>
    private int _motionBucketId = 127;

    /// <summary>
    /// Default number of frames to generate.
    /// </summary>
    private readonly int _defaultNumFrames;

    /// <summary>
    /// Default frames per second.
    /// </summary>
    private readonly int _defaultFPS;

    /// <inheritdoc />
    public virtual int DefaultNumFrames => _defaultNumFrames;

    /// <inheritdoc />
    public virtual int DefaultFPS => _defaultFPS;

    /// <inheritdoc />
    public abstract bool SupportsImageToVideo { get; }

    /// <inheritdoc />
    public abstract bool SupportsTextToVideo { get; }

    /// <inheritdoc />
    public abstract bool SupportsVideoToVideo { get; }

    /// <inheritdoc />
    public virtual int MotionBucketId => _motionBucketId;

    /// <summary>
    /// Gets the temporal VAE for video encoding/decoding.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A temporal VAE processes video frames together,
    /// maintaining consistency across time. It's better than processing each frame
    /// independently because it avoids flickering.
    /// </para>
    /// <para>
    /// A temporal VAE takes and returns [batch, channels, frames, height, width], the layout of a 3D convolution,
    /// while this class's videos and latents are [batch, frames, channels, height, width].
    /// <see cref="EncodeVideoToLatent"/> and <see cref="DecodeVideoLatents"/> convert between the two. When the VAE
    /// also compresses time (an <see cref="IVideoVAEModel{T}"/> whose <see cref="IVideoVAEModel{T}.TemporalCompression"/>
    /// is above one), generation samples <see cref="IVideoVAEModel{T}.GetLatentFrameCount"/> latent frames, so the
    /// decoded clip has the requested number of frames.
    /// </para>
    /// </remarks>
    public virtual IVAEModel<T>? TemporalVAE => null;

    /// <summary>
    /// Gets the noise augmentation strength for input images.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Adding slight noise to the conditioning image encourages the model
    /// to generate motion rather than static frames.
    /// </para>
    /// </remarks>
    public virtual double NoiseAugStrength { get; protected set; } = 0.02;

    /// <summary>
    /// Initializes a new instance of the VideoDiffusionModelBase class.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="defaultNumFrames">Default number of frames to generate.</param>
    /// <param name="defaultFPS">Default frames per second.</param>
    protected VideoDiffusionModelBase(
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        int defaultNumFrames = 25,
        int defaultFPS = 7,
        NeuralNetworkArchitecture<T>? architecture = null)
        : base(options, scheduler, architecture)
    {
        _defaultNumFrames = defaultNumFrames;
        _defaultFPS = defaultFPS;
    }

    #region IVideoDiffusionModel<T> Implementation

    /// <inheritdoc />
    public virtual Tensor<T> GenerateFromImage(
        Tensor<T> inputImage,
        int? numFrames = null,
        int? fps = null,
        int? numInferenceSteps = null,
        int? motionBucketId = null,
        double noiseAugStrength = 0.02,
        int? seed = null)
    {
        if (!SupportsImageToVideo)
            throw new NotSupportedException("This model does not support image-to-video generation.");

        var effectiveNumFrames = numFrames ?? DefaultNumFrames;
        var effectiveFPS = fps ?? DefaultFPS;
        var effectiveMotionBucket = motionBucketId ?? MotionBucketId;

        // Get image dimensions
        var imageShape = inputImage._shape;
        var height = imageShape[2];
        var width = imageShape[3];

        // Encode conditioning image
        var imageEmbedding = EncodeConditioningImage(inputImage, noiseAugStrength, seed);

        // Create motion embedding
        var motionEmbedding = CreateMotionEmbedding(effectiveMotionBucket, effectiveFPS);

        // Calculate video latent dimensions
        var latentHeight = height / VAE.DownsampleFactor;
        var latentWidth = width / VAE.DownsampleFactor;
        var videoLatentShape = new[] { 1, GetLatentFrameCount(effectiveNumFrames), LatentChannels, latentHeight, latentWidth };

        // Generate initial noise for all frames
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);
        using var ancestralNoise = UseAncestralStepNoise(rng);

        // Set up scheduler
        SetSchedulerTimesteps(InferenceSteps(numInferenceSteps, fallback: 25), latents._shape);
        if (ConditionsOnFirstLatentFrame && Scheduler.Timesteps.Length > 0)
        {
            // A predictor that denoises frames separately cannot carry the image from the first frame to the others,
            // so every frame starts from the image latent noised to the first timestep (ConsistI2V's image-derived
            // noise initialization, Ren et al. 2024) and the first frame is held at the image itself.
            latents = NoiseImageLatentIntoEveryFrame(latents, imageEmbedding, Scheduler.Timesteps[0]);
            latents = ReplaceFirstLatentFrame(latents, imageEmbedding);
        }
        else
        {
            // Sigma-space schedulers start from noise of standard deviation sigma_max
            latents = ScaleInitialNoise(latents);
        }

        // Denoising loop with temporal conditioning
        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            // Predict noise for all frames conditioned on image and motion
            var noisePrediction = PredictVideoNoise(
                modelInput,
                timestep,
                imageEmbedding,
                motionEmbedding);

            // Scheduler step for each frame
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
            if (ConditionsOnFirstLatentFrame)
                latents = ReplaceFirstLatentFrame(latents, imageEmbedding);
        }

        // Decode video latents to frames
        return DecodeVideoLatents(latents);
    }

    /// <inheritdoc />
    public virtual Tensor<T> GenerateFromText(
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
        if (!SupportsTextToVideo)
            throw new NotSupportedException("This model does not support text-to-video generation.");

        if (Conditioner == null)
            throw new InvalidOperationException("Text-to-video generation requires a conditioning module.");

        var effectiveNumFrames = numFrames ?? DefaultNumFrames;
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

        // Calculate video latent dimensions
        var latentHeight = height / VAE.DownsampleFactor;
        var latentWidth = width / VAE.DownsampleFactor;
        var videoLatentShape = new[] { 1, GetLatentFrameCount(effectiveNumFrames), LatentChannels, latentHeight, latentWidth };

        // Generate initial noise for all frames
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);
        using var ancestralNoise = UseAncestralStepNoise(rng);

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max
        SetSchedulerTimesteps(steps, latents._shape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            Tensor<T> noisePrediction;

            if (useCFG && negativeEmbedding != null)
            {
                // Classifier-free guidance
                var condPred = PredictVideoNoiseWithText(modelInput, timestep, promptEmbedding);
                var uncondPred = PredictVideoNoiseWithText(modelInput, timestep, negativeEmbedding);
                noisePrediction = ApplyGuidanceVideo(uncondPred, condPred, guidanceScale);
            }
            else
            {
                noisePrediction = PredictVideoNoiseWithText(modelInput, timestep, promptEmbedding);
            }

            // Scheduler step
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        // Decode video latents to frames
        return DecodeVideoLatents(latents);
    }

    /// <inheritdoc />
    public virtual Tensor<T> VideoToVideo(
        Tensor<T> inputVideo,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.7,
        int? numInferenceSteps = null,
        double guidanceScale = 7.5,
        int? seed = null)
    {
        int steps = InferenceSteps(numInferenceSteps, fallback: 50);
        if (!SupportsVideoToVideo)
            throw new NotSupportedException("This model does not support video-to-video transformation.");

        if (Conditioner == null)
            throw new InvalidOperationException("Video-to-video transformation requires a conditioning module.");

        strength = MathPolyfill.Clamp(strength, 0.0, 1.0);
        var useCFG = guidanceScale > 1.0 && NoisePredictor.SupportsCFG;

        // Encode input video to latents
        var latents = EncodeVideoToLatent(inputVideo);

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

        // Calculate starting timestep based on strength
        SetSchedulerTimesteps(steps, latents._shape);
        var startStep = (int)(steps * (1.0 - strength));
        var startTimestep = Scheduler.Timesteps.Skip(startStep).First();

        // Add noise to latents at starting timestep
        var rng = CreateInferenceRng(seed);
        latents = AddNoiseToVideoLatents(latents, startTimestep, rng);
        using var ancestralNoise = UseAncestralStepNoise(rng);

        // Denoising loop (starting from startStep)
        foreach (var timestep in Scheduler.Timesteps.Skip(startStep))
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            Tensor<T> noisePrediction;

            if (useCFG && negativeEmbedding != null)
            {
                var condPred = PredictVideoNoiseWithText(modelInput, timestep, promptEmbedding);
                var uncondPred = PredictVideoNoiseWithText(modelInput, timestep, negativeEmbedding);
                noisePrediction = ApplyGuidanceVideo(uncondPred, condPred, guidanceScale);
            }
            else
            {
                noisePrediction = PredictVideoNoiseWithText(modelInput, timestep, promptEmbedding);
            }

            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        return DecodeVideoLatents(latents);
    }

    /// <inheritdoc />
    public virtual Tensor<T> InterpolateFrames(
        Tensor<T> video,
        int targetFPS,
        FrameInterpolationMethod interpolationMethod = FrameInterpolationMethod.Diffusion)
    {
        var videoShape = video._shape;
        var currentFrames = videoShape[1];
        var currentFPS = DefaultFPS;
        var targetFrames = (int)Math.Ceiling((double)currentFrames * targetFPS / currentFPS);

        if (targetFrames <= currentFrames)
            return video;

        return interpolationMethod switch
        {
            FrameInterpolationMethod.Diffusion => InterpolateFramesDiffusion(video, targetFrames),
            FrameInterpolationMethod.OpticalFlow => InterpolateFramesOpticalFlow(video, targetFrames),
            FrameInterpolationMethod.Linear => InterpolateFramesLinear(video, targetFrames),
            FrameInterpolationMethod.Blend => InterpolateFramesBlend(video, targetFrames),
            _ => InterpolateFramesLinear(video, targetFrames)
        };
    }

    /// <inheritdoc />
    public virtual void SetMotionBucketId(int bucketId)
    {
        if (bucketId < 1 || bucketId > 255)
            throw new ArgumentOutOfRangeException(nameof(bucketId), "Motion bucket ID must be between 1 and 255.");
        _motionBucketId = bucketId;
    }

    /// <inheritdoc />
    public virtual Tensor<T> ExtractFrame(Tensor<T> video, int frameIndex)
    {
        var videoShape = video._shape;
        var numFrames = videoShape[1];

        if (frameIndex < 0 || frameIndex >= numFrames)
            throw new ArgumentOutOfRangeException(nameof(frameIndex), $"Frame index must be between 0 and {numFrames - 1}.");

        var batchSize = videoShape[0];
        var channels = videoShape[2];
        var height = videoShape[3];
        var width = videoShape[4];

        var frameShape = new[] { batchSize, channels, height, width };
        var frame = new Tensor<T>(frameShape);
        var frameSpan = frame.AsWritableSpan();
        var videoSpan = video.AsSpan();

        var frameSize = channels * height * width;
        var frameOffset = frameIndex * frameSize;

        for (int b = 0; b < batchSize; b++)
        {
            var batchOffset = b * numFrames * frameSize;
            for (int i = 0; i < frameSize; i++)
            {
                frameSpan[b * frameSize + i] = videoSpan[batchOffset + frameOffset + i];
            }
        }

        return frame;
    }

    /// <inheritdoc />
    public virtual Tensor<T> FramesToVideo(Tensor<T>[] frames)
    {
        if (frames == null || frames.Length == 0)
            throw new ArgumentException("Frames array must not be empty.", nameof(frames));

        var firstFrame = frames[0];
        var frameShape = firstFrame._shape;
        var batchSize = frameShape[0];
        var channels = frameShape[1];
        var height = frameShape[2];
        var width = frameShape[3];
        var numFrames = frames.Length;

        var videoShape = new[] { batchSize, numFrames, channels, height, width };
        var video = new Tensor<T>(videoShape);
        var videoSpan = video.AsWritableSpan();

        var frameSize = channels * height * width;

        for (int f = 0; f < numFrames; f++)
        {
            var frameSpan = frames[f].AsSpan();
            for (int b = 0; b < batchSize; b++)
            {
                var batchOffset = b * numFrames * frameSize + f * frameSize;
                for (int i = 0; i < frameSize; i++)
                {
                    videoSpan[batchOffset + i] = frameSpan[b * frameSize + i];
                }
            }
        }

        return video;
    }

    #endregion

    #region Protected Methods for Derived Classes

    /// <summary>
    /// Encodes a conditioning image for image-to-video generation.
    /// </summary>
    /// <param name="image">The conditioning image.</param>
    /// <param name="noiseAugStrength">Noise augmentation strength.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The encoded image embedding.</returns>
    protected virtual Tensor<T> EncodeConditioningImage(Tensor<T> image, double noiseAugStrength, int? seed)
    {
        // Add noise augmentation to encourage motion
        if (noiseAugStrength > 0)
        {
            var rng = CreateInferenceRng(seed);
            var noise = DiffusionNoiseHelper<T>.SampleGaussian(image._shape, rng);
            var scaledNoise = DiffusionNoiseHelper<T>.ScaleNoise(noise, noiseAugStrength);

            return EncodeToLatent(Engine.TensorAdd(image, scaledNoise), sampleMode: false);
        }

        return EncodeToLatent(image, sampleMode: false);
    }

    /// <summary>
    /// Creates a motion embedding from the motion bucket ID and FPS.
    /// </summary>
    /// <param name="motionBucketId">The motion intensity.</param>
    /// <param name="fps">Frames per second.</param>
    /// <returns>Motion embedding tensor.</returns>
    protected virtual Tensor<T> CreateMotionEmbedding(int motionBucketId, int fps)
    {
        // Create a simple motion embedding combining bucket ID and FPS
        var embedding = new Tensor<T>(new[] { 1, 2 });
        var span = embedding.AsWritableSpan();

        span[0] = NumOps.FromDouble(motionBucketId / 255.0);
        span[1] = NumOps.FromDouble(fps / 30.0);

        return embedding;
    }

    /// <summary>
    /// Gets whether image-to-video conditions on the image by holding the first latent frame at the image's latent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A model whose noise predictor denoises single frames (a DiT or 2D U-Net) has no input for an image condition, so
    /// <see cref="GenerateFromImage"/> conditions it the way Open-Sora 1.2's mask strategy and LTX-Video's first-frame
    /// conditioning do: the first latent frame is the encoded image, written back after every denoising step, and the
    /// other frames are denoised around it. A model whose predictor takes the image itself (Stable Video Diffusion's
    /// 3D U-Net, which adds or concatenates the image latent to every frame) returns <c>false</c> and conditions through
    /// <see cref="PredictVideoNoise"/> instead.
    /// </para>
    /// </remarks>
    protected virtual bool ConditionsOnFirstLatentFrame => true;

    /// <summary>
    /// Predicts noise for video frames conditioned on image and motion.
    /// </summary>
    /// <param name="latents">Current video latents, frames-first: [batch, frames, channels, height, width].</param>
    /// <param name="timestep">Current timestep.</param>
    /// <param name="imageEmbedding">The conditioning image's latent [batch, channels, height, width].</param>
    /// <param name="motionEmbedding">Motion embedding.</param>
    /// <returns>Predicted noise for all frames, frames-first like <paramref name="latents"/>.</returns>
    /// <remarks>
    /// The default runs <see cref="DiffusionModelBase{T}.NoisePredictor"/> on every frame as one batch
    /// (<see cref="PredictNoisePerFrame"/>); the image enters through the first latent frame
    /// (<see cref="ConditionsOnFirstLatentFrame"/>). A model with a video predictor that takes the image overrides this,
    /// converting to the predictor's layout (a 3D U-Net reads [batch, channels, frames, height, width]).
    /// </remarks>
    protected virtual Tensor<T> PredictVideoNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> motionEmbedding)
        => PredictNoisePerFrame(NoisePredictor, latents, timestep, conditioning: null);

    /// <summary>
    /// Returns every frame of the clip as <paramref name="imageLatent"/> noised with that frame's
    /// <paramref name="noise"/> to <paramref name="timestep"/>, the scheduler's forward process.
    /// </summary>
    /// <param name="noise">Frames-first Gaussian noise [batch, frames, channels, height, width].</param>
    /// <param name="imageLatent">The image's latent [batch, channels, height, width].</param>
    /// <param name="timestep">The timestep denoising starts from.</param>
    /// <returns>The initial latents, each frame depending on the image.</returns>
    /// <remarks>
    /// The start of image-to-video for a predictor that denoises frames separately (see
    /// <see cref="ConditionsOnFirstLatentFrame"/>): with pure noise only the first frame would depend on the image.
    /// Starting every frame from the noised image latent, as ConsistI2V's noise initialization does, gives every frame
    /// the image's layout and colour to denoise toward.
    /// </remarks>
    protected Tensor<T> NoiseImageLatentIntoEveryFrame(Tensor<T> noise, Tensor<T> imageLatent, int timestep)
    {
        var shape = noise._shape;
        if (imageLatent.Length != shape[0] * shape[2] * shape[3] * shape[4])
            throw new ArgumentException(
                $"The image latent [{string.Join(", ", imageLatent._shape)}] does not match a frame of the video " +
                $"latents [{string.Join(", ", shape)}].", nameof(imageLatent));
        var image = Engine.TensorBroadcastTo(
            Engine.Reshape(imageLatent.Contiguous(), new[] { shape[0], 1, shape[2], shape[3], shape[4] }), shape).Contiguous();
        return NoiseToTimestep(image, noise.Contiguous(), timestep);
    }

    /// <summary>
    /// Returns the clip with its first latent frame replaced by <paramref name="imageLatent"/>.
    /// </summary>
    /// <param name="latents">Frames-first video latents [batch, frames, channels, height, width].</param>
    /// <param name="imageLatent">The image's latent [batch, channels, height, width].</param>
    /// <returns>The conditioned clip.</returns>
    protected Tensor<T> ReplaceFirstLatentFrame(Tensor<T> latents, Tensor<T> imageLatent)
    {
        var shape = latents._shape;
        var frameShape = new[] { shape[0], 1, shape[2], shape[3], shape[4] };
        if (imageLatent.Length != shape[0] * shape[2] * shape[3] * shape[4])
            throw new ArgumentException(
                $"The image latent [{string.Join(", ", imageLatent._shape)}] does not match a frame of the video " +
                $"latents [{string.Join(", ", shape)}].", nameof(imageLatent));
        var first = Engine.Reshape(imageLatent.Contiguous(), frameShape);
        if (shape[1] == 1)
            return first;
        return Engine.TensorConcatenate(new[] { first, Engine.TensorNarrow(latents, 1, 1, shape[1] - 1) }, 1).Contiguous();
    }

    /// <summary>
    /// Predicts noise for video frames conditioned on text.
    /// </summary>
    /// <param name="latents">Current video latents.</param>
    /// <param name="timestep">Current timestep.</param>
    /// <param name="textEmbedding">Text embedding.</param>
    /// <returns>Predicted noise for all frames.</returns>
    protected virtual Tensor<T> PredictVideoNoiseWithText(
        Tensor<T> latents,
        int timestep,
        Tensor<T> textEmbedding)
    {
        // Default: predict noise for each frame independently
        var videoShape = latents._shape;
        var numFrames = videoShape[1];
        var result = new Tensor<T>(videoShape);

        for (int f = 0; f < numFrames; f++)
        {
            var frame = ExtractFrameLatent(latents, f);
            var frameNoise = NoisePredictor.PredictNoise(frame, timestep, textEmbedding);
            InsertFrameLatent(result, frameNoise, f);
        }

        return result;
    }

    /// <summary>
    /// Gets the number of latent frames that decode to a clip of <paramref name="frames"/> frames.
    /// </summary>
    /// <param name="frames">The requested clip length.</param>
    /// <returns>
    /// <paramref name="frames"/> when there is no temporal VAE or it keeps every frame; otherwise the temporal VAE's
    /// <see cref="IVideoVAEModel{T}.GetLatentFrameCount"/>.
    /// </returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="frames"/> is not positive, or the temporal VAE compresses time and its latent length for
    /// <paramref name="frames"/> does not decode back to exactly that many frames (CogVideoX's causal VAE decodes
    /// 8k or 8k + 1 frames: 49 from 13 latent frames, but not 5).
    /// </exception>
    protected virtual int GetLatentFrameCount(int frames)
    {
        if (frames <= 0)
            throw new ArgumentOutOfRangeException(nameof(frames), frames, "The number of frames must be positive.");
        if (TemporalVAE is not IVideoVAEModel<T> videoVae || videoVae.TemporalCompression <= 1)
            return frames;

        int latentFrames = videoVae.GetLatentFrameCount(frames);
        if (videoVae.GetDecodedFrameCount(latentFrames) == frames)
            return latentFrames;

        bool RoundTrips(int length) => videoVae.GetDecodedFrameCount(videoVae.GetLatentFrameCount(length)) == length;

        int below = frames - 1;
        while (below > 0 && !RoundTrips(below)) below--;
        // Valid lengths of a temporal VAE recur within a few multiples of its compression; a VAE that caps its decoded
        // length may have none above the request, so the search upward is bounded.
        int searchLimit = (int)Math.Min(int.MaxValue, (long)frames + 4L * videoVae.TemporalCompression);
        long above = (long)frames + 1;
        while (above <= searchLimit && !RoundTrips((int)above)) above++;
        var valid = new List<string>(2);
        if (below > 0) valid.Add(below.ToString(System.Globalization.CultureInfo.InvariantCulture));
        if (above <= searchLimit) valid.Add(above.ToString(System.Globalization.CultureInfo.InvariantCulture));
        throw new ArgumentOutOfRangeException(nameof(frames), frames,
            $"This model's VAE compresses time {videoVae.TemporalCompression}x and cannot decode a clip of {frames} " +
            (valid.Count > 0 ? $"frames; request {string.Join(" or ", valid)}." : "frames."));
    }

    /// <summary>
    /// Exchanges axes 1 and 2 of a 5D video tensor: [batch, frames, channels, height, width] to and from
    /// [batch, channels, frames, height, width], the layout a temporal VAE and 3D convolutions use.
    /// </summary>
    /// <param name="video">A rank-5 video or video-latent tensor.</param>
    /// <returns>A contiguous tensor with axes 1 and 2 exchanged.</returns>
    protected Tensor<T> SwapFrameAndChannelAxes(Tensor<T> video)
    {
        if (video.Rank != 5)
            throw new ArgumentException(
                $"Expected a rank-5 video tensor; got [{string.Join(", ", video._shape)}].", nameof(video));
        return Engine.TensorPermute(video, new[] { 0, 2, 1, 3, 4 }).Contiguous();
    }

    /// <summary>
    /// Predicts the noise of every frame of a clip with a predictor that denoises single frames (a DiT or 2D U-Net):
    /// the frames fold into the batch, [batch, frames, channels, height, width] to [batch * frames, channels, height,
    /// width], so the whole clip runs as one batched call, and the prediction unfolds back to the clip's layout.
    /// </summary>
    /// <param name="predictor">The per-frame noise predictor.</param>
    /// <param name="latents">Frames-first video latents [batch, frames, channels, height, width].</param>
    /// <param name="timestep">The diffusion timestep.</param>
    /// <param name="conditioning">
    /// Optional conditioning shared by every frame of a sample, [batch, ...]; it is repeated once per frame.
    /// </param>
    /// <returns>The predicted noise, frames-first like <paramref name="latents"/>.</returns>
    protected Tensor<T> PredictNoisePerFrame(
        INoisePredictor<T> predictor,
        Tensor<T> latents,
        int timestep,
        Tensor<T>? conditioning)
    {
        if (latents.Rank != 5)
            throw new ArgumentException(
                $"Expected frames-first video latents [batch, frames, channels, height, width]; got [{string.Join(", ", latents._shape)}].",
                nameof(latents));
        var shape = latents._shape;
        int batch = shape[0];
        int frames = shape[1];
        var frameBatch = Engine.Reshape(latents.Contiguous(), new[] { batch * frames, shape[2], shape[3], shape[4] });

        Tensor<T>? frameConditioning = null;
        if (conditioning is not null)
        {
            var condShape = conditioning._shape;
            if (condShape.Length < 2 || condShape[0] != batch)
                throw new ArgumentException(
                    $"Conditioning must be [batch = {batch}, ...]; got [{string.Join(", ", condShape)}].",
                    nameof(conditioning));
            var expanded = new int[condShape.Length + 1];
            var repeated = new int[condShape.Length + 1];
            var folded = new int[condShape.Length];
            expanded[0] = batch;
            expanded[1] = 1;
            repeated[0] = batch;
            repeated[1] = frames;
            folded[0] = batch * frames;
            for (int i = 1; i < condShape.Length; i++)
            {
                expanded[i + 1] = condShape[i];
                repeated[i + 1] = condShape[i];
                folded[i] = condShape[i];
            }
            frameConditioning = Engine.Reshape(
                Engine.TensorBroadcastTo(Engine.Reshape(conditioning, expanded), repeated).Contiguous(), folded);
        }

        var noise = predictor.PredictNoise(frameBatch, timestep, frameConditioning);
        return Engine.Reshape(noise.Contiguous(), new[] { batch, frames, shape[2], shape[3], shape[4] });
    }

    /// <summary>
    /// Encodes a video to latent space.
    /// </summary>
    /// <param name="video">The video tensor [batch, numFrames, channels, height, width].</param>
    /// <returns>Video latents.</returns>
    protected virtual Tensor<T> EncodeVideoToLatent(Tensor<T> video)
    {
        var videoShape = video._shape;
        var numFrames = videoShape[1];

        // Use temporal VAE if available, otherwise encode per-frame. The temporal VAE works channels-first.
        if (TemporalVAE != null)
        {
            return SwapFrameAndChannelAxes(TemporalVAE.Encode(SwapFrameAndChannelAxes(video), sampleMode: true));
        }

        // Encode each frame independently
        var firstFrame = ExtractFrame(video, 0);
        var firstLatent = EncodeToLatent(firstFrame, sampleMode: true);
        var latentShape = firstLatent._shape;

        var videoLatentShape = new[] { videoShape[0], numFrames, latentShape[1], latentShape[2], latentShape[3] };
        var videoLatents = new Tensor<T>(videoLatentShape);

        InsertFrameLatent(videoLatents, firstLatent, 0);

        for (int f = 1; f < numFrames; f++)
        {
            var frame = ExtractFrame(video, f);
            var latent = EncodeToLatent(frame, sampleMode: true);
            InsertFrameLatent(videoLatents, latent, f);
        }

        return videoLatents;
    }

    /// <summary>
    /// Decodes video latents to frames.
    /// </summary>
    /// <param name="latents">Video latents [batch, numFrames, latentChannels, height, width].</param>
    /// <returns>Decoded video [batch, numFrames, channels, height, width].</returns>
    protected virtual Tensor<T> DecodeVideoLatents(Tensor<T> latents)
    {
        var latentShape = latents._shape;
        var numFrames = latentShape[1];

        // Use temporal VAE if available. It reads [batch, channels, frames, height, width]; handing it this class's
        // frames-first latents made it treat the latent channels as frames, so every clip came back with
        // LatentChannels frames whatever was requested.
        if (TemporalVAE != null)
        {
            return SwapFrameAndChannelAxes(TemporalVAE.Decode(SwapFrameAndChannelAxes(latents)));
        }

        // Decode each frame independently
        var frames = new Tensor<T>[numFrames];
        for (int f = 0; f < numFrames; f++)
        {
            var frameLatent = ExtractFrameLatent(latents, f);
            frames[f] = DecodeFromLatent(frameLatent);
        }

        return FramesToVideo(frames);
    }

    /// <summary>
    /// Adds noise to video latents at a specific timestep.
    /// </summary>
    /// <param name="latents">The original latents.</param>
    /// <param name="timestep">The timestep for noise level.</param>
    /// <param name="rng">Random number generator.</param>
    /// <returns>Noisy latents.</returns>
    protected virtual Tensor<T> AddNoiseToVideoLatents(Tensor<T> latents, int timestep, Random rng)
    {
        // In the scheduler's sampling coordinates (x0 + sigma eps for sigma-space schedulers)
        var noise = DiffusionNoiseHelper<T>.SampleGaussian(latents._shape, rng);
        return NoiseToTimestep(latents, noise, timestep);
    }

    /// <summary>
    /// Performs a scheduler step for video latents.
    /// </summary>
    /// <param name="latents">Current latents.</param>
    /// <param name="noisePrediction">Predicted noise.</param>
    /// <param name="timestep">Current timestep.</param>
    /// <returns>Updated latents.</returns>
    /// <remarks>
    /// An ancestral scheduler (<see cref="EulerAncestralDiscreteScheduler{T}"/>) inside a generation that supplies its
    /// seeded generator takes its ancestral step (eta = 1) with fresh Gaussian noise from that generator, as diffusers'
    /// pipelines draw it from their <c>generator</c>; every other scheduler steps deterministically (eta = 0).
    /// </remarks>
    protected virtual Tensor<T> SchedulerStepVideo(Tensor<T> latents, Tensor<T> noisePrediction, int timestep)
    {
        var latentVector = latents.ToVector();
        var noiseVector = noisePrediction.ToVector();
        if (Scheduler is EulerAncestralDiscreteScheduler<T> && _ancestralStepRng is { } rng)
        {
            var stepNoise = DiffusionNoiseHelper<T>.SampleGaussian(latents._shape, rng);
            latentVector = Scheduler.Step(noiseVector, timestep, latentVector, NumOps.One, stepNoise.ToVector());
        }
        else
        {
            latentVector = Scheduler.Step(noiseVector, timestep, latentVector, NumOps.Zero);
        }
        return new Tensor<T>(latents._shape, latentVector);
    }

    /// <summary>
    /// The seeded generator of the generation in progress, from which <see cref="SchedulerStepVideo"/> draws an
    /// ancestral scheduler's step noise; null outside a generation that supplies one.
    /// </summary>
    private Random? _ancestralStepRng;

    /// <summary>
    /// Makes <paramref name="rng"/> the source of ancestral step noise until the returned scope is disposed, which
    /// restores the previous source so a failed or nested generation never leaks its generator into the next one.
    /// </summary>
    private protected IDisposable UseAncestralStepNoise(Random rng)
    {
        var previous = _ancestralStepRng;
        _ancestralStepRng = rng;
        return new AncestralStepNoiseScope(this, previous);
    }

    private sealed class AncestralStepNoiseScope : IDisposable
    {
        private VideoDiffusionModelBase<T>? _owner;
        private readonly Random? _previous;

        public AncestralStepNoiseScope(VideoDiffusionModelBase<T> owner, Random? previous)
        {
            _owner = owner;
            _previous = previous;
        }

        public void Dispose()
        {
            if (_owner is null) return;
            _owner._ancestralStepRng = _previous;
            _owner = null;
        }
    }

    /// <summary>
    /// Applies classifier-free guidance to video noise predictions.
    /// </summary>
    protected virtual Tensor<T> ApplyGuidanceVideo(Tensor<T> unconditional, Tensor<T> conditional, double scale)
    {
        return ApplyGuidance(unconditional, conditional, scale);
    }

    /// <summary>
    /// Extracts a single frame's latent from video latents.
    /// </summary>
    protected virtual Tensor<T> ExtractFrameLatent(Tensor<T> videoLatents, int frameIndex)
    {
        var shape = videoLatents._shape;
        var batchSize = shape[0];
        var channels = shape[2];
        var height = shape[3];
        var width = shape[4];

        var frameShape = new[] { batchSize, channels, height, width };
        var frame = new Tensor<T>(frameShape);
        var frameSpan = frame.AsWritableSpan();
        var videoSpan = videoLatents.AsSpan();

        var frameSize = channels * height * width;
        var numFrames = shape[1];

        for (int b = 0; b < batchSize; b++)
        {
            var batchOffset = b * numFrames * frameSize;
            var srcOffset = batchOffset + frameIndex * frameSize;
            var dstOffset = b * frameSize;

            for (int i = 0; i < frameSize; i++)
            {
                frameSpan[dstOffset + i] = videoSpan[srcOffset + i];
            }
        }

        return frame;
    }

    /// <summary>
    /// Inserts a frame latent into video latents at the specified index.
    /// </summary>
    protected virtual void InsertFrameLatent(Tensor<T> videoLatents, Tensor<T> frameLatent, int frameIndex)
    {
        var shape = videoLatents._shape;
        var batchSize = shape[0];
        var channels = shape[2];
        var height = shape[3];
        var width = shape[4];

        var frameSize = channels * height * width;
        var numFrames = shape[1];
        var videoSpan = videoLatents.AsWritableSpan();
        var frameSpan = frameLatent.AsSpan();

        for (int b = 0; b < batchSize; b++)
        {
            var batchOffset = b * numFrames * frameSize;
            var dstOffset = batchOffset + frameIndex * frameSize;
            var srcOffset = b * frameSize;

            for (int i = 0; i < frameSize; i++)
            {
                videoSpan[dstOffset + i] = frameSpan[srcOffset + i];
            }
        }
    }

    #endregion

    #region Frame Interpolation Methods

    /// <summary>
    /// Interpolates frames using diffusion-based method.
    /// </summary>
    protected virtual Tensor<T> InterpolateFramesDiffusion(Tensor<T> video, int targetFrames)
    {
        // Use diffusion to generate intermediate frames
        // This is a simplified implementation
        var videoShape = video._shape;
        var currentFrames = videoShape[1];

        var interpolatedFrames = new List<Tensor<T>>();
        var ratio = (double)(currentFrames - 1) / (targetFrames - 1);

        for (int i = 0; i < targetFrames; i++)
        {
            var srcIdx = i * ratio;
            var frame0Idx = (int)Math.Floor(srcIdx);
            var frame1Idx = Math.Min(frame0Idx + 1, currentFrames - 1);
            var t = srcIdx - frame0Idx;

            var frame0 = ExtractFrame(video, frame0Idx);
            var frame1 = ExtractFrame(video, frame1Idx);

            // For diffusion interpolation, use SLERP in latent space
            var latent0 = EncodeToLatent(frame0, sampleMode: false);
            var latent1 = EncodeToLatent(frame1, sampleMode: false);
            var interpolated = DiffusionNoiseHelper<T>.SlerpNoise(latent0, latent1, t);
            interpolatedFrames.Add(DecodeFromLatent(interpolated));
        }

        return FramesToVideo(interpolatedFrames.ToArray());
    }

    /// <summary>
    /// Interpolates frames using optical flow. Not implemented yet.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, unless a derived class implements it.</exception>
    protected virtual Tensor<T> InterpolateFramesOpticalFlow(Tensor<T> video, int targetFrames)
    {
        throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} can't interpolate frames with optical flow. Not implemented: the flow estimation. " +
            "Use FrameInterpolationMethod.Blend to mix the neighbouring frames instead.");
    }

    /// <summary>
    /// Interpolates frames using linear interpolation.
    /// </summary>
    protected virtual Tensor<T> InterpolateFramesLinear(Tensor<T> video, int targetFrames)
    {
        var videoShape = video._shape;
        var currentFrames = videoShape[1];

        var interpolatedFrames = new List<Tensor<T>>();
        var ratio = (double)(currentFrames - 1) / (targetFrames - 1);

        for (int i = 0; i < targetFrames; i++)
        {
            var srcIdx = i * ratio;
            var frame0Idx = (int)Math.Floor(srcIdx);
            var frame1Idx = Math.Min(frame0Idx + 1, currentFrames - 1);
            var t = srcIdx - frame0Idx;

            var frame0 = ExtractFrame(video, frame0Idx);
            var frame1 = ExtractFrame(video, frame1Idx);

            var interpolated = LinearBlend(frame0, frame1, t);
            interpolatedFrames.Add(interpolated);
        }

        return FramesToVideo(interpolatedFrames.ToArray());
    }

    /// <summary>
    /// Interpolates frames using blend method.
    /// </summary>
    protected virtual Tensor<T> InterpolateFramesBlend(Tensor<T> video, int targetFrames)
    {
        return InterpolateFramesLinear(video, targetFrames);
    }

    /// <summary>
    /// Linearly blends two frames.
    /// </summary>
    protected virtual Tensor<T> LinearBlend(Tensor<T> frame0, Tensor<T> frame1, double t)
    {
        // result = (1-t) * frame0 + t * frame1 using hardware-accelerated engine
        var tVal = NumOps.FromDouble(t);
        var oneMinusT = NumOps.FromDouble(1.0 - t);
        var term0 = Engine.TensorMultiplyScalar<T>(frame0, oneMinusT);
        var term1 = Engine.TensorMultiplyScalar<T>(frame1, tVal);
        return Engine.TensorAdd<T>(term0, term1);
    }

    #endregion
}
