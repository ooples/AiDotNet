using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// IP-Adapter model for image-based prompt conditioning in diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// IP-Adapter (Image Prompt Adapter) enables using reference images as prompts
/// to guide image generation. It decouples cross-attention for text and image
/// features, allowing fine-grained control over image style, composition, and
/// content transfer.
/// </para>
/// <para>
/// <b>For Beginners:</b> IP-Adapter lets you use pictures as instructions
/// for the AI instead of just text.
///
/// Think of it like:
/// - Showing someone a photo and saying "make something like this"
/// - The AI extracts the style, composition, and content from your image
/// - It then applies those elements to create new images
///
/// Use cases:
/// - Style transfer: "Generate in the style of this artwork"
/// - Face preservation: Keep a person's likeness in different scenes
/// - Object consistency: Maintain the same object across images
/// - Scene composition: Use reference for layout/arrangement
///
/// Key advantage: Combines with text prompts for precise control
/// </para>
/// <para>
/// Technical details:
/// - Uses a pretrained image encoder (like CLIP ViT)
/// - Projects image features to text embedding space
/// - Injects via decoupled cross-attention mechanism
/// - Supports multiple reference images (multi-IP)
/// - Adjustable image prompt weight (0-1)
///
/// Reference: Ye et al., "IP-Adapter: Text Compatible Image Prompt Adapter", 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an IP-Adapter model
/// var ipAdapter = new IPAdapterModel&lt;float&gt;();
///
/// // Generate with image reference
/// var referenceImage = ImageHelper&lt;float&gt;.LoadImage("style_reference.png");
/// var image = ipAdapter.GenerateWithImagePrompt(
///     textPrompt: "A beautiful landscape",
///     imagePrompt: referenceImage,
///     imagePromptWeight: 0.7);
///
/// // Multi-image reference
/// var faceImage = ImageHelper&lt;float&gt;.LoadImage("face.png");
/// var styleImage = ImageHelper&lt;float&gt;.LoadImage("art_style.png");
/// var composed = ipAdapter.GenerateWithMultiImagePrompt(
///     textPrompt: "Portrait painting",
///     imagePrompts: new[] { faceImage, styleImage },
///     imageWeights: new[] { 0.8, 0.5 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models", "https://arxiv.org/abs/2308.06721", Year = 2023, Authors = "Ye et al.")]
public partial class IPAdapterModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_baseUNet);
        RegisterParameterComponent(_vae);
        RegisterParameterComponent(_imageEncoder);
        RegisterParameterComponent(_imageProjector);
    }

    #region Constants

    /// <summary>
    /// Standard IP-Adapter latent channels.
    /// </summary>
    /// <remarks>
    /// 4 latent channels matching the standard SD 1.5 VAE architecture.
    /// </remarks>
    private const int IPA_LATENT_CHANNELS = 4;

    /// <summary>
    /// Standard VAE scale factor.
    /// </summary>
    /// <remarks>
    /// 8x spatial downsampling from pixel space to latent space.
    /// </remarks>
    private const int IPA_VAE_SCALE_FACTOR = 8;

    /// <summary>
    /// CLIP image embedding dimension.
    /// </summary>
    /// <remarks>
    /// 768-dimensional CLIP ViT-L/14 image embeddings used for
    /// projecting reference images into the cross-attention space.
    /// </remarks>
    private const int CLIP_EMBED_DIM = 768;

    #endregion

    #region Fields

    /// <summary>
    /// The base noise predictor (U-Net).
    /// </summary>
    private readonly UNetNoisePredictor<T> _baseUNet;

    /// <summary>
    /// The VAE for encoding/decoding.
    /// </summary>
    private readonly StandardVAE<T> _vae;

    /// <summary>
    /// The text conditioning module.
    /// </summary>
    private readonly IConditioningModule<T>? _conditioner;

    /// <summary>
    /// The image encoder for extracting image features.
    /// </summary>
    private readonly ImageEncoder<T> _imageEncoder;

    /// <summary>
    /// The image projection layer.
    /// </summary>
    private readonly ImageProjector<T> _imageProjector;

    /// <summary>
    /// The image embedding dimension used by the encoder and projector.
    /// </summary>
    private readonly int _embedDim;

    /// <summary>
    /// Default image prompt weight.
    /// </summary>
    private double _imagePromptWeight = 1.0;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _baseUNet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => IPA_LATENT_CHANNELS;

    /// <inheritdoc />

    /// <summary>
    /// Gets or sets the default image prompt weight (0-1).
    /// </summary>
    public double ImagePromptWeight
    {
        get => _imagePromptWeight;
        set => _imagePromptWeight = MathPolyfill.Clamp(value, 0.0, 1.0);
    }

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of IPAdapterModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="baseUNet">Optional base U-Net noise predictor.</param>
    /// <param name="vae">Optional custom VAE.</param>
    /// <param name="conditioner">Optional conditioning module for text encoding.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public IPAdapterModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? baseUNet = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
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
        _conditioner = conditioner;
        // The reference-image encoder's width is a size setting (DiffusionModelOptions.ImageEncoder); unset, it is
        // CLIP's 768.
        int embedDim = ImageEncoderSize.HiddenSize ?? CLIP_EMBED_DIM;
        _embedDim = embedDim;

        _baseUNet = baseUNet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: IPA_LATENT_CHANNELS,
            outputChannels: IPA_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 768,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: IPA_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);

        _imageEncoder = new ImageEncoder<T>(
            imageSize: 224,
            patchSize: 16,
            embedDim: embedDim,
            numLayers: ImageEncoderSize.NumLayers ?? 12,
            numHeads: ImageEncoderSize.NumHeads ?? 12,
            seed: seed);

        _imageProjector = new ImageProjector<T>(
            inputDim: embedDim,
            outputDim: 768,
            numTokens: 4,
            seed: seed);
    }

    #endregion

    /// <summary>
    /// Generates an image with image prompt conditioning.
    /// </summary>
    /// <param name="textPrompt">The text prompt describing the desired image.</param>
    /// <param name="imagePrompt">The reference image for conditioning.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output image width.</param>
    /// <param name="height">Output image height.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="imagePromptWeight">Weight for image prompt (0-1).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image tensor.</returns>
    public virtual Tensor<T> GenerateWithImagePrompt(
        string textPrompt,
        Tensor<T> imagePrompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        double? imagePromptWeight = null,
        int? seed = null)
    {
        var effectiveWeight = imagePromptWeight ?? _imagePromptWeight;

        // Encode image prompt
        var imageFeatures = _imageEncoder.Encode(imagePrompt);
        var imageEmbedding = _imageProjector.Project(imageFeatures);

        // Scale by weight
        if (Math.Abs(effectiveWeight - 1.0) > 1e-6)
        {
            imageEmbedding = ScaleTensor(imageEmbedding, effectiveWeight);
        }

        // Get text conditioning
        Tensor<T>? promptEmbedding = null;
        Tensor<T>? negativeEmbedding = null;
        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;

        if (_conditioner != null)
        {
            var promptTokens = _conditioner.Tokenize(textPrompt);
            promptEmbedding = _conditioner.EncodeText(promptTokens);

            // Combine text and image embeddings
            promptEmbedding = CombineEmbeddings(promptEmbedding, imageEmbedding);

            if (effectiveGuidanceScale > 1.0)
            {
                if (!string.IsNullOrEmpty(negativePrompt))
                {
                    var negTokens = _conditioner.Tokenize(negativePrompt ?? string.Empty);
                    negativeEmbedding = _conditioner.EncodeText(negTokens);
                }
                else
                {
                    negativeEmbedding = _conditioner.GetUnconditionalEmbedding(1);
                }
            }
        }
        else
        {
            // Use image embedding alone
            promptEmbedding = imageEmbedding;
        }

        // Generate using diffusion
        return GenerateWithEmbedding(
            promptEmbedding,
            negativeEmbedding,
            width,
            height,
            numInferenceSteps,
            effectiveGuidanceScale,
            seed);
    }

    /// <summary>
    /// Generates an image with multiple image prompts.
    /// </summary>
    /// <param name="textPrompt">The text prompt.</param>
    /// <param name="imagePrompts">Array of reference images.</param>
    /// <param name="imageWeights">Optional weights for each image.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width.</param>
    /// <param name="height">Output height.</param>
    /// <param name="numInferenceSteps">Number of steps.</param>
    /// <param name="guidanceScale">Guidance scale.</param>
    /// <param name="seed">Random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithMultiImagePrompt(
        string textPrompt,
        Tensor<T>[] imagePrompts,
        double[]? imageWeights = null,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        int? seed = null)
    {
        // Default weights to equal
        var weights = imageWeights ?? Enumerable.Repeat(1.0 / imagePrompts.Length, imagePrompts.Length).ToArray();

        // Encode and combine all image prompts
        Tensor<T>? combinedEmbedding = null;

        for (int i = 0; i < imagePrompts.Length; i++)
        {
            var imageFeatures = _imageEncoder.Encode(imagePrompts[i]);
            var imageEmbedding = _imageProjector.Project(imageFeatures);
            imageEmbedding = ScaleTensor(imageEmbedding, weights[i]);

            if (combinedEmbedding == null)
            {
                combinedEmbedding = imageEmbedding;
            }
            else
            {
                combinedEmbedding = AddTensors(combinedEmbedding, imageEmbedding);
            }
        }

        // Get text conditioning
        Tensor<T>? promptEmbedding = null;
        Tensor<T>? negativeEmbedding = null;
        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;

        if (_conditioner != null && combinedEmbedding != null)
        {
            var promptTokens = _conditioner.Tokenize(textPrompt);
            promptEmbedding = _conditioner.EncodeText(promptTokens);
            promptEmbedding = CombineEmbeddings(promptEmbedding, combinedEmbedding);

            if (effectiveGuidanceScale > 1.0)
            {
                if (!string.IsNullOrEmpty(negativePrompt))
                {
                    var negTokens = _conditioner.Tokenize(negativePrompt ?? string.Empty);
                    negativeEmbedding = _conditioner.EncodeText(negTokens);
                }
                else
                {
                    negativeEmbedding = _conditioner.GetUnconditionalEmbedding(1);
                }
            }
        }
        else
        {
            promptEmbedding = combinedEmbedding;
        }

        return GenerateWithEmbedding(
            promptEmbedding,
            negativeEmbedding,
            width,
            height,
            numInferenceSteps,
            effectiveGuidanceScale,
            seed);
    }

    /// <summary>
    /// Generates image using pre-computed embeddings.
    /// </summary>
    private Tensor<T> GenerateWithEmbedding(
        Tensor<T>? promptEmbedding,
        Tensor<T>? negativeEmbedding,
        int width,
        int height,
        int numInferenceSteps,
        double guidanceScale,
        int? seed)
    {
        // Calculate latent dimensions
        var latentHeight = height / IPA_VAE_SCALE_FACTOR;
        var latentWidth = width / IPA_VAE_SCALE_FACTOR;
        var latentShape = new[] { 1, IPA_LATENT_CHANNELS, latentHeight, latentWidth };

        // Initialize noise
        var rng = CreateInferenceRng(seed);
        var latents = SampleNoiseTensor(latentShape, rng);

        // Set up scheduler
        SetSchedulerTimesteps(numInferenceSteps, latentShape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            latents = DenoiseStep(latents, timestep, modelInput =>
            {
                Tensor<T> noisePrediction;

                if (guidanceScale > 1.0 && negativeEmbedding != null && promptEmbedding != null)
                {
                    var condPred = _baseUNet.PredictNoise(modelInput, timestep, promptEmbedding);
                    var uncondPred = _baseUNet.PredictNoise(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else
                {
                    noisePrediction = _baseUNet.PredictNoise(modelInput, timestep, promptEmbedding);
                }
                return noisePrediction;
            });
        }

        return DecodeFromLatent(latents);
    }

    /// <summary>
    /// Combines text and image embeddings.
    /// </summary>
    private Tensor<T> CombineEmbeddings(Tensor<T> textEmbed, Tensor<T> imageEmbed)
    {
        // Concatenate along token dimension
        // For simplicity, we add the embeddings
        return AddTensors(textEmbed, imageEmbed);
    }

    /// <summary>
    /// Scales a tensor by a scalar value.
    /// </summary>
    private Tensor<T> ScaleTensor(Tensor<T> tensor, double scale)
    {
        return Engine.TensorMultiplyScalar(tensor, NumOps.FromDouble(scale));
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "IP-Adapter",
            Version = "1.0",
            Description = "Image prompt adapter for reference image-guided diffusion generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "unet-decoupled-cross-attention");
        m.SetProperty("base_model", "Stable Diffusion 1.5");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("image_encoder", "CLIP ViT-L/14");
        m.SetProperty("context_dim", 768);
        m.SetProperty("image_prompt_weight", _imagePromptWeight);
        m.SetProperty("latent_channels", IPA_LATENT_CHANNELS);
        return m;
    }
}

/// <summary>
/// Image encoder for extracting features from reference images.
/// </summary>
/// <remarks>
/// <para>
/// A pre-norm ViT in the layout of the CLIP image encoder (Radford et al. 2021): patch projection, a learned class token
/// prepended to the patch tokens, transformer blocks, and a final layer norm. <see cref="Encode"/> returns the patch
/// tokens; <see cref="EncodePooled"/> returns the class token, the single pooled image embedding CLIP reads out.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
public class ImageEncoder<T> : IParameterSource<T>, IStreamingParameterSource<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _imageSize;
    private readonly int _patchSize;
    private readonly int _embedDim;
    private readonly int _numPatches;
    private readonly int _numHeads;
    private readonly DenseLayer<T> _patchEmbed;

    // CLIP's class_embedding: a learned token in front of the patch tokens whose final state is the pooled embedding.
    private readonly PrependCLSTokenLayer<T> _classToken;

    // One pre-norm ViT block per layer, LayersPerBlock entries each:
    // [norm1, self-attention, norm2, ffn-in, ffn-out], then one final norm.
    private readonly List<LayerBase<T>> _transformerLayers;
    private readonly LayerNormalizationLayer<T> _finalNorm;
    private const int LayersPerBlock = 5;

    /// <summary>Gets the embedding width.</summary>
    public int EmbedDim => _embedDim;

    /// <summary>Gets the number of transformer blocks.</summary>
    public int NumLayers => _transformerLayers.Count / LayersPerBlock;

    /// <summary>Gets the number of self-attention heads in each block.</summary>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Initializes a new ImageEncoder.
    /// </summary>
    public ImageEncoder(
        int imageSize = 224,
        int patchSize = 16,
        int embedDim = 768,
        int numLayers = 12,
        int numHeads = 12,
        int? seed = null)
    {
        if (imageSize <= 0) throw new ArgumentOutOfRangeException(nameof(imageSize), "imageSize must be positive.");
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize), "patchSize must be positive.");
        if (imageSize % patchSize != 0)
            throw new ArgumentException($"imageSize ({imageSize}) must be evenly divisible by patchSize ({patchSize}).", nameof(patchSize));
        if (embedDim <= 0) throw new ArgumentOutOfRangeException(nameof(embedDim), "embedDim must be positive.");
        if (numLayers < 0) throw new ArgumentOutOfRangeException(nameof(numLayers), "numLayers must not be negative.");
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads), "numHeads must be positive.");
        if (embedDim % numHeads != 0)
            throw new ArgumentException($"embedDim ({embedDim}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));

        _imageSize = imageSize;
        _patchSize = patchSize;
        _embedDim = embedDim;
        _numHeads = numHeads;
        _numPatches = (imageSize / patchSize) * (imageSize / patchSize);

        var patchDim = 3 * patchSize * patchSize; // RGB patches
        _patchEmbed = new DenseLayer<T>(embedDim, (IActivationFunction<T>?)null, InitializationStrategies<T>.Lazy);
        // Patch projection consumes [numPatches, patchDim] tokens, not the whole flattened image.
        _patchEmbed.ResolveShapesOnly(new[] { _numPatches, patchDim });

        // CLIP initializes its class embedding with standard deviation width^-0.5.
        _classToken = new PrependCLSTokenLayer<T>(embedDim, initScale: 1.0 / Math.Sqrt(embedDim), seed: seed);

        // The blocks see the class token and the patch tokens.
        var tokenShape = new[] { _numPatches + 1, embedDim };
        _transformerLayers = new List<LayerBase<T>>();
        for (int i = 0; i < numLayers; i++)
        {
            // Pre-norm ViT block (as in the CLIP image encoder): x + Attn(LN(x)), then x + MLP(LN(x)).
            var norm1 = new LayerNormalizationLayer<T>(embedDim);
            norm1.ResolveShapesOnly(tokenShape);
            _transformerLayers.Add(norm1);

            var attention = new MultiHeadAttentionLayer<T>(numHeads, embedDim / numHeads, initializationStrategy: InitializationStrategies<T>.Lazy);
            attention.ResolveShapesOnly(tokenShape);
            _transformerLayers.Add(attention);

            var norm2 = new LayerNormalizationLayer<T>(embedDim);
            norm2.ResolveShapesOnly(tokenShape);
            _transformerLayers.Add(norm2);

            var ffnIn = new DenseLayer<T>(embedDim * 4, (IActivationFunction<T>?)null, InitializationStrategies<T>.Lazy);
            ffnIn.ResolveShapesOnly(tokenShape);
            _transformerLayers.Add(ffnIn);

            var ffnOut = new DenseLayer<T>(embedDim, (IActivationFunction<T>?)null, InitializationStrategies<T>.Lazy);
            ffnOut.ResolveShapesOnly(new[] { _numPatches + 1, embedDim * 4 });
            _transformerLayers.Add(ffnOut);
        }

        _finalNorm = new LayerNormalizationLayer<T>(embedDim);
        _finalNorm.ResolveShapesOnly(tokenShape);
    }

    /// <summary>
    /// Number of trainable parameters across patch projection, class token and transformer layers.
    /// Computed live from each sublayer so it reflects current state regardless of
    /// when the layers were resolved.
    /// </summary>
    public long ParameterCount
    {
        get
        {
            int total = checked((int)(_patchEmbed.ParameterCount + _classToken.ParameterCount));
            foreach (var layer in _transformerLayers)
            {
                total = checked(total + (int)layer.ParameterCount);
            }
            return checked(total + (int)_finalNorm.ParameterCount);
        }
    }

    /// <summary>
    /// Encodes an image into feature embeddings: one per patch, [numPatches, embedDim].
    /// </summary>
    public Tensor<T> Encode(Tensor<T> image)
    {
        var tokens = EncodeTokens(image);
        return AiDotNetEngine.Current.TensorSlice(tokens, new[] { 1, 0 }, new[] { _numPatches, _embedDim });
    }

    /// <summary>
    /// Encodes an image into its single pooled embedding, [1, embedDim]: the class token's final state, as CLIP pools.
    /// </summary>
    public Tensor<T> EncodePooled(Tensor<T> image)
    {
        var tokens = EncodeTokens(image);
        return AiDotNetEngine.Current.TensorSlice(tokens, new[] { 0, 0 }, new[] { 1, _embedDim });
    }

    /// <summary>The class token followed by the patch tokens after the final norm, [numPatches + 1, embedDim].</summary>
    private Tensor<T> EncodeTokens(Tensor<T> image)
    {
        // Extract [numPatches, patchDim] tokens from a [B, 3, H, W] image so the
        // patch projection matches its resolved input shape.
        var flatImage = FlattenPatches(image);
        var embeddings = _patchEmbed.Forward(flatImage);

        var engine = AiDotNetEngine.Current;
        var withClass = _classToken.Forward(engine.Reshape(embeddings, new[] { 1, _numPatches, _embedDim }));

        // Apply the transformer blocks.
        var x = engine.Reshape(withClass, new[] { _numPatches + 1, _embedDim });
        for (int i = 0; i < _transformerLayers.Count; i += LayersPerBlock)
        {
            var attended = _transformerLayers[i + 1].Forward(_transformerLayers[i].Forward(x));
            x = AddTensors(x, attended);

            var h = _transformerLayers[i + 3].Forward(_transformerLayers[i + 2].Forward(x));
            h = ApplyGelu(h);
            h = _transformerLayers[i + 4].Forward(h);
            x = AddTensors(x, h);
        }

        x = _finalNorm.Forward(x);
        return x;
    }

    /// <summary>
    /// Splits a <c>[1, 3, imageSize, imageSize]</c> image into <c>[numPatches, patchDim]</c>
    /// row-major patch tokens. This simplified encoder only supports batch size 1 — the
    /// strides below would walk the wrong memory for any other batch dimension. Anything
    /// outside the supported shape fails fast instead of corrupting the embedding.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="image"/> is not exactly rank-4 with shape
    /// <c>[1, 3, _imageSize, _imageSize]</c>.
    /// </exception>
    private Tensor<T> FlattenPatches(Tensor<T> image)
    {
        if (image.Shape.Length != 4)
        {
            throw new ArgumentException(
                $"Expected image shape [B, C, H, W]; got rank {image.Shape.Length} " +
                $"with shape [{string.Join(",", image.Shape)}].",
                nameof(image));
        }
        if (image.Shape[0] != 1)
        {
            throw new ArgumentException(
                $"ImageEncoder currently supports batch size 1 only; got batch={image.Shape[0]}. " +
                "Loop over batch elements and call Encode per image until batched extraction is implemented.",
                nameof(image));
        }
        if (image.Shape[1] != 3)
        {
            throw new ArgumentException(
                $"ImageEncoder expects 3 input channels (RGB); got {image.Shape[1]}.",
                nameof(image));
        }
        if (image.Shape[2] != _imageSize || image.Shape[3] != _imageSize)
        {
            throw new ArgumentException(
                $"ImageEncoder expects spatial size {_imageSize}x{_imageSize}, got " +
                $"{image.Shape[2]}x{image.Shape[3]}.",
                nameof(image));
        }

        int channels = image.Shape[1];
        int patchDim = channels * _patchSize * _patchSize;
        int patchesPerSide = _imageSize / _patchSize;

        var flat = new T[_numPatches * patchDim];
        // Source memory layout: [B=1, C, H, W]; we read the first batch element only.
        var src = image.AsSpan();
        int hStride = _imageSize;
        int cStride = _imageSize * _imageSize;

        for (int py = 0; py < patchesPerSide; py++)
        {
            for (int px = 0; px < patchesPerSide; px++)
            {
                int patchIdx = py * patchesPerSide + px;
                int dst = patchIdx * patchDim;
                for (int c = 0; c < channels; c++)
                {
                    for (int dy = 0; dy < _patchSize; dy++)
                    {
                        int srcRow = (py * _patchSize + dy) * hStride + c * cStride + px * _patchSize;
                        for (int dx = 0; dx < _patchSize; dx++)
                        {
                            flat[dst++] = src[srcRow + dx];
                        }
                    }
                }
            }
        }
        return new Tensor<T>(new[] { _numPatches, patchDim }, new Vector<T>(flat));
    }

    private Tensor<T> ApplyGelu(Tensor<T> x)
    {
        // GELU tanh approximation 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), as a fresh tensor off the tape
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            return AiDotNetEngine.Current.TensorGELU(x);
        }
    }

    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return AiDotNetEngine.Current.TensorAdd(a, b);
    }

    // Keep the same order as legacy flat checkpoints. The latent diffusion
    // reader accepts both a single component vector and the per-layer stream.
    private sealed class EncoderLayers(ImageEncoder<T> encoder) : ControlLayerSet<T>
    {
        protected override IEnumerable<ILayer<T>> Layers()
        {
            yield return encoder._patchEmbed;
            yield return encoder._classToken;
            foreach (var layer in encoder._transformerLayers) yield return layer;
            yield return encoder._finalNorm;
        }
    }

    IEnumerable<Tensor<T>> IStreamingParameterSource<T>.GetParameterChunks()
        => new EncoderLayers(this).GetParameterChunks();

    void IStreamingParameterSource<T>.SetParameterChunks(IEnumerable<Tensor<T>> chunks)
        => new EncoderLayers(this).SetParameterChunks(chunks);

    /// <summary>
    /// Gets all parameters.
    /// </summary>
    public Vector<T> GetParameters() => new EncoderLayers(this).GetParameters();

    /// <summary>
    /// Sets all parameters.
    /// </summary>
    public void SetParameters(Vector<T> parameters)
    {
        var offset = 0;
        int count = checked((int)_patchEmbed.ParameterCount);
        _patchEmbed.SetParameters(parameters.GetSubVector(offset, count));
        offset += count;
        count = checked((int)_classToken.ParameterCount);
        _classToken.SetParameters(parameters.GetSubVector(offset, count));
        offset += count;
        foreach (var layer in _transformerLayers)
        {
            count = checked((int)layer.ParameterCount);
            layer.SetParameters(parameters.GetSubVector(offset, count));
            offset += count;
        }

        count = checked((int)_finalNorm.ParameterCount);
        _finalNorm.SetParameters(parameters.GetSubVector(offset, count));
        offset += count;
        if (offset != parameters.Length)
            throw new ArgumentException($"Expected {offset} parameters, got {parameters.Length}.", nameof(parameters));
    }
}

/// <summary>
/// Projects image features to text embedding space.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public class ImageProjector<T> : IParameterSource<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _inputDim;
    private readonly int _outputDim;
    private readonly int _numTokens;
    private readonly DenseLayer<T> _projection;
    private readonly DenseLayer<T> _tokenExpansion;

    /// <summary>
    /// Number of trainable parameters across the projection + token-expansion layers.
    /// Computed live from the underlying lazy layers so it reflects current state.
    /// </summary>
    public long ParameterCount => _projection.ParameterCount + _tokenExpansion.ParameterCount;

    /// <summary>
    /// Initializes a new ImageProjector.
    /// </summary>
    public ImageProjector(
        int inputDim = 768,
        int outputDim = 768,
        int numTokens = 4,
        int? seed = null)
    {
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim), "inputDim must be positive.");
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim), "outputDim must be positive.");
        if (numTokens <= 0) throw new ArgumentOutOfRangeException(nameof(numTokens), "numTokens must be positive.");

        _inputDim = inputDim;
        _outputDim = outputDim;
        _numTokens = numTokens;

        _projection = new DenseLayer<T>(outputDim, (IActivationFunction<T>?)null, InitializationStrategies<T>.Lazy);
        _tokenExpansion = new DenseLayer<T>(outputDim * numTokens, (IActivationFunction<T>?)null, InitializationStrategies<T>.Lazy);

        // Pre-resolve shapes only so ParameterCount works without eagerly allocating weights
        // until first forward or parameter access.
        _projection.ResolveShapesOnly(new[] { 1, inputDim });
        _tokenExpansion.ResolveShapesOnly(new[] { 1, outputDim });
    }

    /// <summary>
    /// Projects image features to IP embedding.
    /// </summary>
    public Tensor<T> Project(Tensor<T> imageFeatures)
    {
        var projected = _projection.Forward(imageFeatures);
        var expanded = _tokenExpansion.Forward(projected);

        // Reshape to [batch, numTokens, outputDim]
        var batchSize = imageFeatures.Shape[0];
        return new Tensor<T>(new[] { batchSize, _numTokens, _outputDim }, expanded.ToVector());
    }

    /// <summary>
    /// Gets all parameters.
    /// </summary>
    public Vector<T> GetParameters()
    {
        return Vector<T>.Concatenate(_projection.GetParameters(), _tokenExpansion.GetParameters());
    }

    /// <summary>
    /// Sets all parameters.
    /// </summary>
    public void SetParameters(Vector<T> parameters)
    {
        var offset = 0;
        int count = checked((int)_projection.ParameterCount);
        _projection.SetParameters(parameters.GetSubVector(offset, count));
        offset += count;
        count = checked((int)_tokenExpansion.ParameterCount);
        _tokenExpansion.SetParameters(parameters.GetSubVector(offset, count));
    }
}
