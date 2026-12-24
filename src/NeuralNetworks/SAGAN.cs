using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Self-Attention GAN (SAGAN) — a deep convolutional GAN whose generator maps a
/// 1D latent vector to an image and whose discriminator scores images as real or
/// fake. SAGAN (Zhang et al. 2019) augments the DCGAN backbone with self-attention
/// and spectral normalization for long-range coherence and training stability.
///
/// For Beginners:
/// A GAN has two networks competing: a generator (the "artist") that turns random
/// noise into images, and a discriminator (the "critic") that tells real images
/// from generated ones. As in every GAN since Goodfellow et al. 2014, the
/// generator's INPUT is a 1D latent noise vector z (e.g. 128 numbers). Its first
/// layer is a fully-connected projection that reshapes z into a small spatial
/// feature map, which transposed convolutions then upsample into a full image.
/// SAGAN's distinctive ingredient is self-attention, letting each location attend
/// to the whole feature map so global structure stays consistent.
///
/// This implementation derives from <see cref="GenerativeAdversarialNetwork{T}"/>,
/// which provides the proven adversarial training loop (tape-based generator and
/// discriminator updates with BCE-with-logits, per Goodfellow 2014 §3 / Radford
/// 2015), and builds paper-faithful generator/discriminator architectures:
///   • Generator: latent[B, latentSize] → Dense → Reshape[C₀, s, s] → ⟨Deconv 4×4
///     stride 2 + BatchNorm + ReLU⟩×log₂(target/s) → Deconv → image[C, H, W] (Tanh).
///   • Discriminator: image[C, H, W] → ⟨Conv 4×4 stride 2 (+ BatchNorm) + LeakyReLU⟩
///     → Conv → logit (no final sigmoid; BCE-with-logits is the criterion).
///
/// Based on "Self-Attention Generative Adversarial Networks" by Zhang et al. (2019).
/// </summary>
/// <example>
/// <code>
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new SAGAN&lt;float&gt;(latentSize: 128, imageChannels: 3, imageHeight: 64, imageWidth: 64))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type for computations (e.g., double, float).</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Self-Attention Generative Adversarial Networks", "https://arxiv.org/abs/1805.08318", Year = 2019, Authors = "Han Zhang, Ian Goodfellow, Dimitris Metaxas, Augustus Odena")]
public partial class SAGAN<T> : GenerativeAdversarialNetwork<T>
{
    private readonly SAGANOptions _options;
    private readonly int _latentSize;
    private readonly int _numClasses;
    private readonly int _imageChannels;
    private readonly int _imageHeight;
    private readonly int _imageWidth;
    private readonly int _generatorChannels;
    private readonly int _discriminatorChannels;
    private readonly int[] _attentionLayers;

    /// <summary>Gets the size of the latent (noise) vector input to the generator.</summary>
    public int LatentSize => _latentSize;

    /// <summary>
    /// Gets the number of classes for conditional generation (0 for unconditional).
    /// </summary>
    public int NumClasses => _numClasses;

    /// <summary>
    /// Gets whether the generator's and discriminator's weights are spectrally normalized (Miyato et al. 2018), as
    /// set by <see cref="SAGANOptions.UseSpectralNormalization"/> when the networks were built. Spectral normalization
    /// constrains the discriminator's Lipschitz constant and, in SAGAN, also conditions the generator.
    /// </summary>
    public bool UseSpectralNormalization { get; }

    /// <summary>
    /// Gets the stages after which a self-attention block (Zhang et al. 2019) is placed: generator upsampling stage i
    /// (0 is the first) and discriminator downsampling stage i (0 is the input convolution). A stage the network
    /// does not have at its image size, or the generator's output stage, has no feature map to attend over and is
    /// skipped.
    /// </summary>
    public int[] AttentionLayers => _attentionLayers;

    private static readonly int[] DefaultAttentionLayers = [2, 3];

    /// <summary>
    /// Initializes a SAGAN with paper-faithful architectures built from the image
    /// dimensions and latent size. This is the primary constructor; the generator
    /// takes a 1D latent vector (Zhang et al. 2019 / Goodfellow 2014).
    /// </summary>
    /// <param name="latentSize">Size of the latent (noise) vector input to the generator.</param>
    /// <param name="imageChannels">Number of image channels (1 grayscale, 3 RGB).</param>
    /// <param name="imageHeight">Height of generated images.</param>
    /// <param name="imageWidth">Width of generated images.</param>
    /// <param name="numClasses">Number of classes (0 for unconditional).</param>
    /// <param name="generatorChannels">Base feature maps in the generator (default 64).</param>
    /// <param name="discriminatorChannels">Base feature maps in the discriminator (default 64).</param>
    /// <param name="attentionLayers">Indices of layers where self-attention is applied.</param>
    /// <param name="lossFunction">Optional loss; defaults to BCE-with-logits for stable training.</param>
    /// <param name="options">Optional SAGAN options.</param>
    public SAGAN(
        int latentSize,
        int imageChannels,
        int imageHeight,
        int imageWidth,
        SAGANOptions? options = null,
        int[]? attentionLayers = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            GanArchitectureSeed.Build(options?.Seed, "generator", () =>
                CreateSAGANGeneratorArchitecture(latentSize, imageChannels, imageHeight, imageWidth, options?.GeneratorChannels ?? 64,
                    options?.UseSpectralNormalization ?? true, attentionLayers ?? DefaultAttentionLayers)),
            GanArchitectureSeed.Build(options?.Seed, "discriminator", () =>
                CreateSAGANDiscriminatorArchitecture(imageChannels, imageHeight, imageWidth, options?.DiscriminatorChannels ?? 64,
                    options?.UseSpectralNormalization ?? true, attentionLayers ?? DefaultAttentionLayers)),
            InputType.ThreeDimensional,
            generatorOptimizer: null,
            discriminatorOptimizer: null,
            // BCE-with-logits: the discriminator emits a raw logit (no final sigmoid),
            // and this criterion fuses log-sigmoid + BCE into one numerically stable op
            // whose gradient (sigmoid(x) − target) never collapses at init. A plain
            // sigmoid+BCE clamps predictions to [1e-7, 1-1e-7] and zeroes the gradient
            // the moment the deep Conv/BN/LeakyReLU stack saturates the sigmoid — the
            // "parameters did not change after training" failure mode.
            lossFunction ?? new BinaryCrossEntropyWithLogitsLoss<T>(),
            options: new GenerativeAdversarialNetworkOptions
            {
                MaxGradNorm = (options ??= new SAGANOptions()).MaxGradNorm,
                DiscriminatorSteps = options.CriticIterations,
                Seed = options.Seed,
            },
            defaultGeneratorOptimizerOptions: CreateAdamOptimizerOptions(0.0001, 0.0, 0.9),
            defaultDiscriminatorOptimizerOptions: CreateAdamOptimizerOptions(0.0004, 0.0, 0.9))
    {
        _options = options;
        _options.Validate();
        Options = _options;
        _latentSize = latentSize;
        _numClasses = _options.NumClasses;
        _imageChannels = imageChannels;
        _imageHeight = imageHeight;
        _imageWidth = imageWidth;
        _generatorChannels = _options.GeneratorChannels;
        _discriminatorChannels = _options.DiscriminatorChannels;
        _attentionLayers = (int[])(attentionLayers ?? DefaultAttentionLayers).Clone();
        UseSpectralNormalization = _options.UseSpectralNormalization;
    }

    /// <summary>
    /// Backward-compatible constructor that accepts explicit generator/discriminator
    /// architectures. The architectures are used only to derive the image dimensions
    /// (a GAN generator always consumes a 1D latent, so the paper-faithful generator
    /// and discriminator are built internally from latentSize / image dimensions).
    /// </summary>
    /// <param name="generatorArchitecture">Generator architecture (used for image-dimension fallback only).</param>
    /// <param name="discriminatorArchitecture">Discriminator architecture (used for image-dimension fallback only).</param>
    /// <param name="latentSize">Size of the latent vector.</param>
    /// <param name="imageChannels">Number of image channels.</param>
    /// <param name="imageHeight">Height of generated images.</param>
    /// <param name="imageWidth">Width of generated images.</param>
    /// <param name="numClasses">Number of classes (0 for unconditional).</param>
    /// <param name="generatorChannels">Base feature maps in the generator.</param>
    /// <param name="discriminatorChannels">Base feature maps in the discriminator.</param>
    /// <param name="attentionLayers">Indices of layers where self-attention is applied.</param>
    /// <param name="inputType">Retained for API compatibility (unused — the generator is 1D-latent).</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <param name="initialLearningRate">Retained for API compatibility (the base GAN configures its optimizers).</param>
    /// <param name="options">Optional SAGAN options.</param>
    public SAGAN(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        SAGANOptions? options = null,
        int[]? attentionLayers = null,
        ILossFunction<T>? lossFunction = null)
        : this((options?.LatentSize ?? 128),
               (options?.ImageChannels ?? 3) > 0 ? (options?.ImageChannels ?? 3) : (discriminatorArchitecture.InputDepth > 0 ? discriminatorArchitecture.InputDepth : 3),
               (options?.ImageHeight ?? 64) > 0 ? (options?.ImageHeight ?? 64) : (discriminatorArchitecture.InputHeight > 0 ? discriminatorArchitecture.InputHeight : 64),
               (options?.ImageWidth ?? 64) > 0 ? (options?.ImageWidth ?? 64) : (discriminatorArchitecture.InputWidth > 0 ? discriminatorArchitecture.InputWidth : 64), attentionLayers: attentionLayers, lossFunction: lossFunction, options: options)
    {
    }

    /// <summary>
    /// Convenience constructor deriving image dimensions from a single architecture.
    /// </summary>
    /// <param name="architecture">Architecture used to derive image channels/height/width.</param>
    /// <param name="latentSize">Size of the latent vector (typically 128).</param>
    /// <param name="numClasses">Number of classes (0 for unconditional).</param>
    /// <param name="options">Optional SAGAN options.</param>
    public SAGAN(
        NeuralNetworkArchitecture<T> architecture,
        SAGANOptions? options = null)
        : this((options?.LatentSize ?? 128),
               architecture.InputDepth > 0 ? architecture.InputDepth : 3,
               architecture.InputHeight > 0 ? architecture.InputHeight : 64,
               architecture.InputWidth > 0 ? architecture.InputWidth : 64, options: options)
    {
    }

    // 4 for images of 4 * 2^k pixels, otherwise the size from 2 to 8 that leaves a whole number of doubling stages.
    private static int InitialSpatialSize(int targetSize)
    {
        if (targetSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetSize), targetSize, "Target image size must be positive.");
        if (targetSize % 4 == 0 && (targetSize / 4 & (targetSize / 4 - 1)) == 0) return 4;
        for (int stages = 2; stages <= 6; stages++)
        {
            if (targetSize % (1 << stages) == 0 && targetSize >> stages is >= 2 and <= 8) return targetSize >> stages;
        }

        return 4;
    }

    private static ILayer<T> Normalized(ILayer<T> layer, bool spectralNormalization)
        => spectralNormalization ? new SpectralNormalizationLayer<T>(layer) : layer;

    /// <summary>
    /// Builds the generator (Zhang et al. 2019 on the DCGAN backbone of Radford et al. 2015, section 3): a dense
    /// projection of the latent reshaped into a small feature map, then transposed convolutions that double it to the
    /// image. The weights are spectrally normalized when <paramref name="spectralNormalization"/> is set, and a
    /// <see cref="SelfAttention2DLayer{T}"/> follows each listed intermediate stage.
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateSAGANGeneratorArchitecture(
        int latentSize,
        int imageChannels,
        int imageHeight,
        int imageWidth,
        int featureMaps,
        bool spectralNormalization,
        int[] attentionStages)
    {
        ValidateAttentionStages(attentionStages);
        int targetSize = Math.Min(imageHeight, imageWidth);
        int initialSpatialSize = InitialSpatialSize(targetSize);
        int initialChannels = featureMaps * 8;
        int initialFeatureMapSize = initialChannels * initialSpatialSize * initialSpatialSize;

        var layers = new List<ILayer<T>>
        {
            // Project & reshape the latent into the initial feature map.
            Normalized(
                new FullyConnectedLayer<T>(latentSize, initialFeatureMapSize, (IActivationFunction<T>)new IdentityActivation<T>()),
                spectralNormalization),
            new ReshapeLayer<T>([initialChannels, initialSpatialSize, initialSpatialSize]),
        };

        int currentChannels = initialChannels;
        int currentSize = initialSpatialSize;

        // Each stage doubles the spatial dims (Deconv 4×4 stride 2 padding 1) and
        // halves channels; the final stage outputs imageChannels with Tanh.
        for (int stage = 0; currentSize < targetSize; stage++)
        {
            bool isFinal = currentSize * 2 >= targetSize;
            int nextChannels = isFinal ? imageChannels : currentChannels / 2;
            IActivationFunction<T> activation = isFinal
                ? new TanhActivation<T>()
                : new ReLUActivation<T>();

            layers.Add(Normalized(
                DeconvolutionalLayer<T>.WithInputDepth(currentChannels, nextChannels, kernelSize: 4, stride: 2, padding: 1,
                    activationFunction: activation),
                spectralNormalization));

            // BatchNorm on intermediate stages only (no normalization on the output
            // layer — paper Fig. 1 / §3 guideline).
            if (!isFinal)
            {
                layers.Add(new BatchNormalizationLayer<T>());
                if (Array.IndexOf(attentionStages, stage) >= 0)
                    layers.Add(new SelfAttention2DLayer<T>(nextChannels));
            }

            currentChannels = nextChannels;
            currentSize *= 2;
        }

        return new NeuralNetworkArchitecture<T>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Medium,
            inputSize: latentSize,
            outputSize: imageChannels * imageHeight * imageWidth,
            layers: layers);
    }

    /// <summary>
    /// Builds the discriminator: strided convolutions (no pooling) downsample the image, BatchNorm after every conv
    /// except the input layer, LeakyReLU(0.2) throughout, and a final conv collapses to a single logit (Radford 2015
    /// section 3). The weights are spectrally normalized when <paramref name="spectralNormalization"/> is set, and a
    /// <see cref="SelfAttention2DLayer{T}"/> follows each listed downsampling stage (stage 0 is the input conv).
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateSAGANDiscriminatorArchitecture(
        int imageChannels,
        int imageHeight,
        int imageWidth,
        int featureMaps,
        bool spectralNormalization,
        int[] attentionStages)
    {
        ValidateAttentionStages(attentionStages);
        var layers = new List<ILayer<T>>();

        int targetSize = Math.Min(imageHeight, imageWidth);
        int currentSize = targetSize;
        int currentChannels = featureMaps;

        // First Conv: imageChannels → featureMaps, no BatchNorm on the input layer.
        layers.Add(Normalized(
            ConvolutionalLayer<T>.WithInputDepth(imageChannels, featureMaps, kernelSize: 4, stride: 2, padding: 1,
                activationFunction: new LeakyReLUActivation<T>(0.2)),
            spectralNormalization));
        currentSize /= 2;
        if (Array.IndexOf(attentionStages, 0) >= 0)
            layers.Add(new SelfAttention2DLayer<T>(featureMaps));

        // Strided-conv blocks (Conv → BatchNorm → LeakyReLU) until spatial dim is 4×4.
        for (int stage = 1; currentSize > 4; stage++)
        {
            int nextChannels = currentChannels * 2;
            layers.Add(Normalized(
                ConvolutionalLayer<T>.WithInputDepth(currentChannels, nextChannels, kernelSize: 4, stride: 2, padding: 1,
                    activationFunction: new IdentityActivation<T>()),
                spectralNormalization));
            layers.Add(new BatchNormalizationLayer<T>());
            layers.Add(new ActivationLayer<T>((IActivationFunction<T>)new LeakyReLUActivation<T>(0.2)));
            if (Array.IndexOf(attentionStages, stage) >= 0)
                layers.Add(new SelfAttention2DLayer<T>(nextChannels));
            currentChannels = nextChannels;
            currentSize /= 2;
        }

        // Final Conv collapses [currentChannels, 4, 4] → [1, 1, 1]; identity activation
        // (raw logit), no BatchNorm on the output layer.
        layers.Add(Normalized(
            ConvolutionalLayer<T>.WithInputDepth(currentChannels, 1, kernelSize: 4, stride: 1, padding: 0,
                activationFunction: new IdentityActivation<T>()),
            spectralNormalization));

        // Flatten the 1×1 spatial output to [batch, 1] so it matches the label shape
        // consumed by BCE-with-logits.
        layers.Add(new FlattenLayer<T>());

        return new NeuralNetworkArchitecture<T>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Medium,
            inputDepth: imageChannels,
            inputHeight: imageHeight,
            inputWidth: imageWidth,
            outputSize: 1,
            layers: layers);
    }

    private static void ValidateAttentionStages(int[] attentionStages)
    {
        foreach (int stage in attentionStages)
            if (stage < 0)
                throw new ArgumentOutOfRangeException(nameof(attentionStages), stage,
                    "Self-attention stage indices must be non-negative.");
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "SAGAN",
            Version = "1.0",
            AdditionalInfo = new Dictionary<string, object>
            {
                ["ModelType"] = "SAGAN",
                ["LatentSize"] = _latentSize,
                ["NumClasses"] = _numClasses,
                ["ImageChannels"] = _imageChannels,
                ["ImageHeight"] = _imageHeight,
                ["ImageWidth"] = _imageWidth,
                ["GeneratorChannels"] = _generatorChannels,
                ["DiscriminatorChannels"] = _discriminatorChannels,
                ["UseSpectralNormalization"] = UseSpectralNormalization
            }
        };

        metadata.SetProperty("ModelType", "SAGAN");
        metadata.SetProperty("LatentSize", _latentSize);
        metadata.SetProperty("NumClasses", _numClasses);
        metadata.SetProperty("ImageChannels", _imageChannels);
        metadata.SetProperty("ImageHeight", _imageHeight);
        metadata.SetProperty("ImageWidth", _imageWidth);

        return metadata;
    }
}
