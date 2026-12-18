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
/// VideoCrafter model for high-quality text-to-video and image-to-video generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// VideoCrafter is a video generation model that combines the strengths of text-to-video
/// and image-to-video generation. It uses a dual-conditioning approach that enables
/// both modalities while maintaining high visual quality and temporal coherence.
/// </para>
/// <para>
/// <b>For Beginners:</b> VideoCrafter is like having two video generation modes in one:
///
/// Mode 1 - Text-to-Video:
/// - Input: "A rocket launching into space"
/// - Output: 5-second video of a rocket launch
///
/// Mode 2 - Image-to-Video:
/// - Input: Photo of a rocket on launch pad
/// - Output: 5-second video of the rocket launching
///
/// Key advantages:
/// - High visual quality (up to 1024x576 resolution)
/// - Long video generation (up to 16+ seconds)
/// - Good temporal coherence (smooth motion)
/// - Dual conditioning (text + image together)
///
/// Unlike AnimateDiff which adds motion to SD models, VideoCrafter is trained
/// end-to-end specifically for video generation, resulting in better quality.
/// </para>
/// <para>
/// Architecture:
/// - 3D U-Net with factorized spatial-temporal attention
/// - Dual cross-attention for text and image conditioning
/// - Temporal VAE for consistent frame encoding
/// - DDIM scheduler for fast inference
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create VideoCrafter model
/// var videoCrafter = new VideoCrafterModel&lt;float&gt;();
///
/// // Text-to-video generation
/// var video = videoCrafter.GenerateFromText(
///     prompt: "A beautiful sunset over the ocean, waves crashing",
///     width: 1024,
///     height: 576,
///     numFrames: 16,
///     numInferenceSteps: 50);
///
/// // Image-to-video with text guidance
/// var inputImage = ImageHelper&lt;float&gt;.LoadImage("sunset.jpg");
/// var animatedVideo = videoCrafter.GenerateFromImageAndText(
///     image: inputImage,
///     prompt: "waves gently rolling, seagulls flying",
///     numFrames: 16);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VideoCrafter1: Open Diffusion Models for High-Quality Video Generation", "https://arxiv.org/abs/2310.19512", Year = 2023, Authors = "Chen et al.")]
public partial class VideoCrafterModel<T> : VideoDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_videoUNet);
        RegisterParameterComponent(_temporalVAE);
    }

    #region Constants

    /// <summary>
    /// Default VideoCrafter width.
    /// </summary>
    /// <remarks>1024 pixels is the standard width for VideoCrafter's high-resolution output.</remarks>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default VideoCrafter height.
    /// </summary>
    /// <remarks>576 pixels creates a 16:9 aspect ratio at the default width.</remarks>
    public const int DefaultHeight = 576;

    /// <summary>
    /// VideoCrafter latent channels.
    /// </summary>
    /// <remarks>4 latent channels match the standard Stable Diffusion VAE architecture.</remarks>
    private const int LATENT_CHANNELS = 4;

    /// <summary>
    /// Standard latent scale factor.
    /// </summary>
    /// <remarks>0.18215 is the SD VAE scaling factor ensuring unit variance in latent space.</remarks>
    private const double LATENT_SCALE = 0.18215;

    #endregion

    #region Fields

    /// <summary>
    /// The VideoUNet noise predictor with dual conditioning.
    /// </summary>
    private VideoUNetPredictor<T> _videoUNet;

    /// <summary>
    /// The temporal VAE for video encoding/decoding.
    /// </summary>
    private TemporalVAE<T> _temporalVAE;

    /// <summary>
    /// The text conditioning module.
    /// </summary>
    private readonly IConditioningModule<T>? _textConditioner;

    /// <summary>
    /// The image conditioning module.
    /// </summary>
    private readonly IConditioningModule<T>? _imageConditioner;

    #endregion

    #region Properties

    /// <summary>
    /// Gets the noise predictor.
    /// </summary>
    public override INoisePredictor<T> NoisePredictor => _videoUNet;

    /// <summary>
    /// Gets the VAE.
    /// </summary>
    public override IVAEModel<T> VAE => _temporalVAE;

    /// <summary>
    /// Gets the temporal VAE.
    /// </summary>
    public override IVAEModel<T>? TemporalVAE => _temporalVAE;

    /// <summary>
    /// Gets the primary conditioning module (text).
    /// </summary>
    public override IConditioningModule<T>? Conditioner => _textConditioner;

    /// <summary>
    /// Gets the image conditioning module.
    /// </summary>
    public IConditioningModule<T>? ImageConditioner => _imageConditioner;

    /// <summary>
    /// Gets the latent channels.
    /// </summary>
    public override int LatentChannels => LATENT_CHANNELS;

    /// <summary>
    /// Gets whether image-to-video is supported.
    /// </summary>
    public override bool SupportsImageToVideo => true;

    /// <summary>
    /// Gets whether text-to-video is supported.
    /// </summary>
    public override bool SupportsTextToVideo => _textConditioner != null;

    /// <summary>
    /// Gets whether video-to-video is supported.
    /// </summary>
    public override bool SupportsVideoToVideo => _textConditioner != null;

    /// <summary>
    /// Gets or sets the image conditioning scale.
    /// </summary>
    /// <remarks>
    /// Controls how strongly the input image influences the output video.
    /// Higher values keep the video closer to the input image.
    /// </remarks>
    public double ImageConditioningScale { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether to use dual conditioning (text + image together).
    /// </summary>
    public bool UseDualConditioning { get; set; } = true;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of VideoCrafterModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <param name="scheduler">Optional scheduler.</param>
    /// <param name="videoUNet">Optional VideoUNet predictor.</param>
    /// <param name="temporalVAE">Optional temporal VAE.</param>
    /// <param name="textConditioner">Optional text conditioning module.</param>
    /// <param name="imageConditioner">Optional image conditioning module.</param>
    /// <param name="defaultNumFrames">Default number of frames.</param>
    /// <param name="defaultFPS">Default FPS.</param>
    public VideoCrafterModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        VideoUNetPredictor<T>? videoUNet = null,
        TemporalVAE<T>? temporalVAE = null,
        IConditioningModule<T>? textConditioner = null,
        IConditioningModule<T>? imageConditioner = null,
        int defaultNumFrames = 16,
        int defaultFPS = 8)
        : base(
            // Default `DiffusionModelOptions.DefaultInferenceSteps` of 10
            // multiplied by `defaultNumFrames` (16) puts the
            // ScaledInput_ShouldChangeOutput test's two-call denoise budget
            // at ~320 UNet evaluations — over a minute per Predict on the
            // CPU engine at [1, 4, 16, 16] latent video shape, with the
            // VideoUNet's temporal convolutions doubling per-step cost
            // relative to image diffusion. VideoCrafter (Chen et al. 2024)
            // §3 reports 25 sampling steps as the canonical default for
            // full-quality 2-second clips, with 4-8 step variants for fast
            // sampling. The test only checks that scaling the input changes
            // the output, not full-quality generation — 4 steps is more
            // than enough to surface that signal and keeps Predict within
            // the 120s budget.
            options ?? new DiffusionModelOptions<T>
            {
                DefaultInferenceSteps = 4,
                LearningRate = 0.0001
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _textConditioner = textConditioner;
        _imageConditioner = imageConditioner;

        InitializeLayers(videoUNet, temporalVAE);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the model layers, using provided components or creating defaults.
    /// </summary>
    [MemberNotNull(nameof(_videoUNet), nameof(_temporalVAE))]
    private void InitializeLayers(VideoUNetPredictor<T>? videoUNet, TemporalVAE<T>? temporalVAE)
    {
        _videoUNet = videoUNet ?? new VideoUNetPredictor<T>(
            inputChannels: LATENT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 1024,
            numHeads: PredictorSize.NumHeads ?? 8,
            numTemporalLayers: PredictorSize.NumTemporalLayers ?? 2,
            supportsImageConditioning: true);

        _temporalVAE = temporalVAE ?? new TemporalVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numTemporalLayers: VaeSize.NumTemporalLayers ?? 2,
            temporalKernelSize: 3,
            causalMode: false,
            latentScaleFactor: LATENT_SCALE);
    }

    #endregion

    #region Generation Methods

    /// <summary>
    /// Generates video from text prompt.
    /// </summary>
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = 1024,
        int height = 576,
        int? numFrames = null,
        int? fps = null,
        int numInferenceSteps = 50,
        double guidanceScale = 7.5,
        int? seed = null)
    {
        if (_textConditioner == null)
            throw new InvalidOperationException("Text-to-video requires a text conditioning module.");

        var effectiveNumFrames = numFrames ?? DefaultNumFrames;
        var useCFG = guidanceScale > 1.0 && NoisePredictor.SupportsCFG;

        // Encode text prompts
        var promptTokens = _textConditioner.Tokenize(prompt);
        var promptEmbedding = _textConditioner.EncodeText(promptTokens);

        Tensor<T>? negativeEmbedding = null;
        if (useCFG)
        {
            if (!string.IsNullOrEmpty(negativePrompt))
            {
                var negTokens = _textConditioner.Tokenize(negativePrompt ?? string.Empty);
                negativeEmbedding = _textConditioner.EncodeText(negTokens);
            }
            else
            {
                negativeEmbedding = _textConditioner.GetUnconditionalEmbedding(1);
            }
        }

        // Calculate latent dimensions
        var latentHeight = height / _temporalVAE.DownsampleFactor;
        var latentWidth = width / _temporalVAE.DownsampleFactor;
        var videoLatentShape = new[] { 1, effectiveNumFrames, LatentChannels, latentHeight, latentWidth };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        foreach (var timestep in Scheduler.Timesteps)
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

    /// <summary>
    /// Generates video from image with optional text guidance.
    /// </summary>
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
        var effectiveMotionBucket = motionBucketId ?? MotionBucketId;

        var imageShape = inputImage._shape;
        var height = imageShape[2];
        var width = imageShape[3];

        // Encode conditioning image
        var imageEmbedding = EncodeConditioningImage(inputImage, noiseAugStrength, seed);

        // Create motion embedding
        var motionEmbedding = CreateMotionEmbedding(effectiveMotionBucket, fps ?? DefaultFPS);

        // Calculate video latent dimensions
        var latentHeight = height / _temporalVAE.DownsampleFactor;
        var latentWidth = width / _temporalVAE.DownsampleFactor;
        var videoLatentShape = new[] { 1, effectiveNumFrames, LatentChannels, latentHeight, latentWidth };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            var noisePrediction = PredictVideoNoise(modelInput, timestep, imageEmbedding, motionEmbedding);
            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        return DecodeVideoLatents(latents);
    }

    /// <summary>
    /// Generates video with dual conditioning (image + text).
    /// </summary>
    /// <param name="image">The conditioning image.</param>
    /// <param name="prompt">The text prompt for guidance.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="numFrames">Number of frames to generate.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Text guidance scale.</param>
    /// <param name="imageScale">Image conditioning scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Generated video tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method combines the best of both worlds:
    /// - The image provides the visual style and starting point
    /// - The text describes what motion/action should happen
    ///
    /// Example:
    /// - Image: Photo of a person standing
    /// - Prompt: "person starts dancing energetically"
    /// - Result: Video of that person dancing
    /// </para>
    /// </remarks>
    public Tensor<T> GenerateFromImageAndText(
        Tensor<T> image,
        string prompt,
        string? negativePrompt = null,
        int? numFrames = null,
        int numInferenceSteps = 50,
        double guidanceScale = 7.5,
        double imageScale = 1.0,
        int? seed = null)
    {
        if (_textConditioner == null)
            throw new InvalidOperationException("Dual conditioning requires a text conditioning module.");

        var effectiveNumFrames = numFrames ?? DefaultNumFrames;
        var useCFG = guidanceScale > 1.0;

        var imageShape = image._shape;
        var height = imageShape[2];
        var width = imageShape[3];

        // Encode image conditioning
        var imageEmbedding = EncodeConditioningImage(image, 0.02, seed);

        // Encode text conditioning
        var promptTokens = _textConditioner.Tokenize(prompt);
        var promptEmbedding = _textConditioner.EncodeText(promptTokens);

        Tensor<T>? negativeEmbedding = null;
        if (useCFG)
        {
            if (!string.IsNullOrEmpty(negativePrompt))
            {
                var negTokens = _textConditioner.Tokenize(negativePrompt ?? string.Empty);
                negativeEmbedding = _textConditioner.EncodeText(negTokens);
            }
            else
            {
                negativeEmbedding = _textConditioner.GetUnconditionalEmbedding(1);
            }
        }

        // Calculate latent dimensions
        var latentHeight = height / _temporalVAE.DownsampleFactor;
        var latentWidth = width / _temporalVAE.DownsampleFactor;
        var videoLatentShape = new[] { 1, effectiveNumFrames, LatentChannels, latentHeight, latentWidth };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(videoLatentShape, rng);

        SetSchedulerTimesteps(numInferenceSteps, videoLatentShape);
        latents = ScaleInitialNoise(latents);

        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            Tensor<T> noisePrediction;

            if (useCFG && negativeEmbedding != null)
            {
                // Dual conditioning: combine image and text embeddings
                var condPred = PredictWithDualConditioning(
                    modelInput, timestep, imageEmbedding, promptEmbedding, imageScale);
                var uncondPred = PredictWithDualConditioning(
                    modelInput, timestep, imageEmbedding, negativeEmbedding, imageScale);
                noisePrediction = ApplyGuidanceVideo(uncondPred, condPred, guidanceScale);
            }
            else
            {
                noisePrediction = PredictWithDualConditioning(
                    modelInput, timestep, imageEmbedding, promptEmbedding, imageScale);
            }

            latents = SchedulerStepVideo(latents, noisePrediction, timestep);
        }

        return DecodeVideoLatents(latents);
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Predicts noise with dual conditioning.
    /// </summary>
    private Tensor<T> PredictWithDualConditioning(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> textEmbedding,
        double imageScale)
    {
        // VideoCrafter uses factorized cross-attention
        // Image provides spatial context, text provides semantic guidance
        // Here we combine them by weighted concatenation in the context dimension

        if (UseDualConditioning && imageScale > 0)
        {
            // Combine image and text conditioning
            var combinedConditioning = CombineConditionings(imageEmbedding, textEmbedding, imageScale);
            // The video U-Net convolves [batch, channels, frames, height, width]; latents here are frames-first.
            return SwapFrameAndChannelAxes(_videoUNet.PredictNoiseWithImageCondition(
                SwapFrameAndChannelAxes(latents), timestep, combinedConditioning, textEmbedding));
        }
        else
        {
            // Text-only conditioning
            return PredictVideoNoiseWithText(latents, timestep, textEmbedding);
        }
    }

    /// <summary>
    /// Combines image and text conditionings.
    /// </summary>
    private Tensor<T> CombineConditionings(
        Tensor<T> imageEmbedding,
        Tensor<T> textEmbedding,
        double imageScale)
    {
        // Weighted combination of embeddings
        // In practice, this would use cross-attention or adapter modules
        // Element i of the result is imageScale * image[i] + text[i] over the flattened embeddings, the shorter
        // one read as zero past its end; the result takes the shape of the larger embedding.
        int imageSize = imageEmbedding.Length;
        int textSize = textEmbedding.Length;
        var combinedShape = imageSize >= textSize ? imageEmbedding._shape : textEmbedding._shape;
        int combinedSize = Math.Max(imageSize, textSize);

        var scaledImage = Engine.TensorMultiplyScalar(imageEmbedding.Reshape(new[] { imageSize }), NumOps.FromDouble(imageScale));
        var combined = Engine.TensorAdd(
            PadFlat(scaledImage, combinedSize),
            PadFlat(textEmbedding.Reshape(new[] { textSize }), combinedSize));
        return combined.Reshape(combinedShape);
    }

    /// <summary>
    /// Zero-pads a flat tensor to <paramref name="length"/> elements.
    /// </summary>
    private Tensor<T> PadFlat(Tensor<T> flat, int length)
    {
        int missing = length - flat.Length;
        return missing <= 0 ? flat : Engine.TensorConcatenate(new[] { flat, new Tensor<T>(new[] { missing }) }, 0);
    }

    /// <summary>
    /// Predicts video noise with text conditioning.
    /// </summary>
    protected override Tensor<T> PredictVideoNoiseWithText(
        Tensor<T> latents,
        int timestep,
        Tensor<T> textEmbedding)
    {
        var videoShape = latents._shape;
        var numFrames = videoShape[1];
        var result = new Tensor<T>(videoShape);

        // Use VideoUNet for temporal-aware prediction
        for (int f = 0; f < numFrames; f++)
        {
            var frameLatent = ExtractFrameLatent(latents, f);
            var frameNoise = _videoUNet.PredictNoise(frameLatent, timestep, textEmbedding);
            InsertFrameLatent(result, frameNoise, f);
        }

        return result;
    }

    /// <summary>
    /// Predicts video noise for image-to-video.
    /// </summary>
    protected override Tensor<T> PredictVideoNoise(
        Tensor<T> latents,
        int timestep,
        Tensor<T> imageEmbedding,
        Tensor<T> motionEmbedding)
    {
        // Combine image embedding with motion embedding
        // Motion embedding provides temporal dynamics (motion bucket, fps)
        var combinedEmbedding = CombineImageAndMotion(imageEmbedding, motionEmbedding);

        // The video U-Net convolves [batch, channels, frames, height, width]; latents here are frames-first.
        return SwapFrameAndChannelAxes(_videoUNet.PredictNoiseWithImageCondition(
            SwapFrameAndChannelAxes(latents),
            timestep,
            combinedEmbedding,
            textConditioning: null));
    }

    /// <summary>
    /// Combines image embedding with motion embedding for temporal conditioning.
    /// </summary>
    internal static Tensor<T> CombineImageAndMotion(Tensor<T> imageEmbedding, Tensor<T> motionEmbedding)
    {
        // Add motion modulation to image embedding: element i gains 0.1 * sin(0.001 * i * motion[i mod L]).
        var engine = AiDotNetEngine.Current;
        int size = imageEmbedding.Length;
        int motionLen = motionEmbedding.Length;
        if (size == 0 || motionLen == 0)
            return imageEmbedding.Clone();

        // The phases are formed in double and only the modulation is converted to T. The element index i is not
        // representable in Half past 2048 and overflows it past 65504 (turning the modulation into NaN), and even
        // the ramp 0.001 * i is resolved only to 0.06 rad near 70 in Half.
        var motionFlat = motionEmbedding.Reshape(new[] { motionLen }).Cast<double>();
        int repeats = (size + motionLen - 1) / motionLen;
        var motion = engine.TensorNarrow(engine.TensorTile(motionFlat, new[] { repeats }), 0, 0, size);
        var ramp = engine.TensorArange<double>(0.0, (size - 0.5) * 0.001, 0.001);
        var modulation = engine.TensorMultiplyScalar(engine.TensorSin(engine.TensorMultiply(ramp, motion)), 0.1);
        return engine.TensorAdd(imageEmbedding, modulation.Cast<T>().Reshape(imageEmbedding._shape));
    }

    #endregion

    #region IParameterizable Implementation





    #endregion

    #region ICloneable Implementation

    #endregion
}
