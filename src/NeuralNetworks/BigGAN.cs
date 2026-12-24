using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// BigGAN (Brock et al. 2018) — a large-scale GAN for high-fidelity image generation.
///
/// For Beginners:
/// BigGAN scales up GAN training (very large batches, high model capacity, class
/// conditioning) to produce extremely high-quality images. As in every GAN, the
/// generator's input is a 1D latent noise vector z, which a first dense layer
/// projects and reshapes into a small spatial feature map before transposed
/// convolutions upsample it to a full image (Brock et al. 2018: "the first linear
/// layer projects z … then reshapes into a spatial feature map"; Goodfellow 2014 §3).
///
/// This implementation derives from <see cref="GenerativeAdversarialNetwork{T}"/>,
/// which supplies the proven tape-based adversarial training, and builds a
/// paper-faithful DCGAN-style backbone (1D-latent generator, strided-conv
/// discriminator). The generator is class-conditional: a shared class embedding feeds
/// conditional batch normalization, and the discriminator is a projection discriminator.
/// Weights are spectrally normalized and both networks carry a self-attention block.
/// Pass the class with <see cref="GenerateConditional"/> and <see cref="TrainStep"/>;
/// bare noise generates without a class.
///
/// Based on "Large Scale GAN Training for High Fidelity Natural Image Synthesis"
/// by Brock et al. (2019).
/// </summary>
/// <example>
/// <code>
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 120 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new BigGAN&lt;float&gt;(
///         latentSize: 128, numClasses: 10, classEmbeddingDim: 128,
///         imageChannels: 3, imageHeight: 64, imageWidth: 64))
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
[ResearchPaper("Large Scale GAN Training for High Fidelity Natural Image Synthesis", "https://arxiv.org/abs/1809.11096", Year = 2019, Authors = "Andrew Brock, Jeff Donahue, Karen Simonyan")]
public partial class BigGAN<T> : GenerativeAdversarialNetwork<T>
{
    private readonly BigGANOptions _options;
    private readonly int _latentSize;
    private readonly int _numClasses;
    private readonly int _classEmbeddingDim;
    private readonly int _imageChannels;
    private readonly int _imageHeight;
    private readonly int _imageWidth;
    private readonly int _generatorChannels;
    private readonly int _discriminatorChannels;

    /// <summary>Gets the size of the latent (noise) vector input to the generator.</summary>
    public int LatentSize => _latentSize;

    /// <summary>Gets the number of classes for conditional generation.</summary>
    public int NumClasses => _numClasses;

    /// <summary>Gets the dimensionality of the class embedding.</summary>
    public int ClassEmbeddingDim => _classEmbeddingDim;

    /// <summary>Gets or sets the truncation threshold for the truncation trick.</summary>
    public double TruncationThreshold { get; set; }

    /// <summary>Gets or sets whether the truncation trick is applied at generation time.</summary>
    public bool UseTruncation { get; set; }

    /// <summary>
    /// Gets whether the generator's and discriminator's weights are spectrally normalized (Miyato et al. 2018), as set
    /// by <see cref="BigGANOptions.UseSpectralNormalization"/> when the networks were built.
    /// </summary>
    public bool UseSpectralNormalization { get; }

    /// <summary>
    /// Gets whether the networks contain a self-attention block (Zhang et al. 2019), as set by
    /// <see cref="BigGANOptions.UseSelfAttention"/> when the networks were built.
    /// </summary>
    public bool UseSelfAttention { get; }

    /// <summary>
    /// Initializes a BigGAN with paper-faithful architectures built from the image
    /// dimensions and latent size. This is the primary constructor; the generator
    /// takes a 1D latent vector (Brock et al. 2018 / Goodfellow 2014).
    /// </summary>
    /// <param name="latentSize">Size of the latent (noise) vector input to the generator.</param>
    /// <param name="numClasses">Number of classes for conditional generation.</param>
    /// <param name="classEmbeddingDim">Dimensionality of the class embedding.</param>
    /// <param name="imageChannels">Number of image channels (1 grayscale, 3 RGB).</param>
    /// <param name="imageHeight">Height of generated images.</param>
    /// <param name="imageWidth">Width of generated images.</param>
    /// <param name="generatorChannels">Base feature maps in the generator (default 96).</param>
    /// <param name="discriminatorChannels">Base feature maps in the discriminator (default 96).</param>
    /// <param name="lossFunction">Optional loss; defaults to BCE-with-logits for stable training.</param>
    /// <param name="options">Optional BigGAN options.</param>
    public BigGAN(
        int latentSize,
        int numClasses,
        int classEmbeddingDim,
        int imageChannels,
        int imageHeight,
        int imageWidth,
        BigGANOptions? options = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            CreateBigGANGeneratorArchitecture(latentSize, numClasses, classEmbeddingDim, imageChannels, imageHeight, imageWidth,
                options?.GeneratorChannels ?? 96, options?.UseSpectralNormalization ?? true, options?.UseSelfAttention ?? true),
            CreateBigGANDiscriminatorArchitecture(imageChannels, imageHeight, imageWidth, options?.DiscriminatorChannels ?? 96,
                numClasses, options?.UseSpectralNormalization ?? true, options?.UseSelfAttention ?? true),
            InputType.ThreeDimensional,
            generatorOptimizer: null,
            discriminatorOptimizer: null,
            lossFunction ?? new BinaryCrossEntropyWithLogitsLoss<T>(),
            options: null,
            defaultGeneratorOptimizerOptions: CreateAdamOptimizerOptions(0.0001, 0.0, 0.999),
            defaultDiscriminatorOptimizerOptions: CreateAdamOptimizerOptions(0.0004, 0.0, 0.999))
    {
        _options = options ?? new BigGANOptions();
        _options.Validate();
        if (latentSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(latentSize), latentSize, "Latent size must be positive.");
        if (numClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(numClasses), numClasses, "Number of classes must be positive.");
        if (classEmbeddingDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(classEmbeddingDim), classEmbeddingDim, "Class embedding dimension must be positive.");

        Options = _options;
        _latentSize = latentSize;
        _numClasses = numClasses;
        _classEmbeddingDim = classEmbeddingDim;
        _imageChannels = imageChannels;
        _imageHeight = imageHeight;
        _imageWidth = imageWidth;
        _generatorChannels = _options.GeneratorChannels;
        _discriminatorChannels = _options.DiscriminatorChannels;
        TruncationThreshold = 1.0;
        UseTruncation = false;
        UseSpectralNormalization = _options.UseSpectralNormalization;
        UseSelfAttention = _options.UseSelfAttention;

        // The generator takes bare noise [latent] (its architecture's input) or noise and a one-hot class
        // [latent + classes] (GenerateConditional, Brock et al.'s G(z, y)): the network must accept both.
        if (Generator is FeedForwardNeuralNetwork<T> generator)
            generator.AcceptAdditionalInputShape(new[] { latentSize + numClasses });
    }

    /// <summary>
    /// Backward-compatible constructor that accepts explicit generator/discriminator
    /// architectures. The architectures are used only to derive image dimensions (a
    /// GAN generator always consumes a 1D latent, so the paper-faithful generator and
    /// discriminator are built internally from latentSize / image dimensions).
    /// </summary>
    /// <param name="generatorArchitecture">Generator architecture (image-dimension fallback only).</param>
    /// <param name="discriminatorArchitecture">Discriminator architecture (image-dimension fallback only).</param>
    /// <param name="latentSize">Size of the latent vector.</param>
    /// <param name="numClasses">Number of classes for conditional generation.</param>
    /// <param name="classEmbeddingDim">Dimensionality of the class embedding.</param>
    /// <param name="imageChannels">Number of image channels.</param>
    /// <param name="imageHeight">Height of generated images.</param>
    /// <param name="imageWidth">Width of generated images.</param>
    /// <param name="generatorChannels">Base feature maps in the generator.</param>
    /// <param name="discriminatorChannels">Base feature maps in the discriminator.</param>
    /// <param name="inputType">Retained for API compatibility (unused — the generator is 1D-latent).</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <param name="initialLearningRate">Retained for API compatibility (the base GAN configures its optimizers).</param>
    /// <param name="options">Optional BigGAN options.</param>
    public BigGAN(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        BigGANOptions? options = null,
        ILossFunction<T>? lossFunction = null)
        : this((options?.LatentSize ?? 120), (options?.NumClasses ?? 1000), (options?.ClassEmbeddingDim ?? 128),
               (options?.ImageChannels ?? 3) > 0 ? (options?.ImageChannels ?? 3) : (discriminatorArchitecture.InputDepth > 0 ? discriminatorArchitecture.InputDepth : 3),
               (options?.ImageHeight ?? 128) > 0 ? (options?.ImageHeight ?? 128) : (discriminatorArchitecture.InputHeight > 0 ? discriminatorArchitecture.InputHeight : 128),
               (options?.ImageWidth ?? 128) > 0 ? (options?.ImageWidth ?? 128) : (discriminatorArchitecture.InputWidth > 0 ? discriminatorArchitecture.InputWidth : 128), lossFunction: lossFunction, options: options)
    {
    }

    /// <summary>
    /// Builds the class-conditional generator (Brock et al. 2019): a shared class embedding, conditional batch norm
    /// driven by [z, embedding(y)], spectrally normalized weights and a self-attention block.
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateBigGANGeneratorArchitecture(
        int latentSize,
        int numClasses,
        int classEmbeddingDim,
        int imageChannels,
        int imageHeight,
        int imageWidth,
        int featureMaps,
        bool spectralNormalization,
        bool selfAttention)
    {
        ValidateSizes(latentSize, numClasses, classEmbeddingDim);
        int imageSize = Math.Min(imageHeight, imageWidth);
        var body = new BigGanGeneratorBody<T>(latentSize, numClasses, classEmbeddingDim, imageChannels, imageSize,
            featureMaps, spectralNormalization, selfAttention);
        return new NeuralNetworkArchitecture<T>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Medium,
            inputSize: latentSize,
            outputSize: imageChannels * imageHeight * imageWidth,
            layers: new List<ILayer<T>> { body });
    }

    /// <summary>
    /// Builds the projection discriminator (Miyato and Koyama 2018; Brock et al. 2019): spectrally normalized strided
    /// convolutions with a self-attention block, sum-pooled features φ(x), and the logit ψ(φ(x)) + ⟨embed(y), φ(x)⟩
    /// (the class term only when the class is given).
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateBigGANDiscriminatorArchitecture(
        int imageChannels,
        int imageHeight,
        int imageWidth,
        int featureMaps,
        int numClasses,
        bool spectralNormalization,
        bool selfAttention)
    {
        int imageSize = Math.Min(imageHeight, imageWidth);
        var body = new BigGanDiscriminatorBody<T>(imageChannels, imageSize, featureMaps, Math.Max(1, numClasses),
            spectralNormalization, selfAttention);
        return new NeuralNetworkArchitecture<T>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Medium,
            inputDepth: imageChannels,
            inputHeight: imageHeight,
            inputWidth: imageWidth,
            outputSize: 1,
            layers: new List<ILayer<T>> { body });
    }

    private static void ValidateSizes(int latentSize, int numClasses, int classEmbeddingDim)
    {
        if (latentSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(latentSize), latentSize, "Latent size must be positive.");
        if (numClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(numClasses), numClasses, "Number of classes must be positive.");
        if (classEmbeddingDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(classEmbeddingDim), classEmbeddingDim, "Class embedding dimension must be positive.");
    }

    private BigGanDiscriminatorBody<T> DiscriminatorBody => (BigGanDiscriminatorBody<T>)Discriminator.Layers[0];

    /// <summary>
    /// Generates images of the given classes.
    /// </summary>
    /// <param name="noise">The latent rows, [batch, LatentSize].</param>
    /// <param name="classLabels">One-hot classes, [batch, NumClasses].</param>
    /// <returns>The generated images.</returns>
    public Tensor<T> GenerateConditional(Tensor<T> noise, Tensor<T> classLabels)
    {
        ValidateLabels(classLabels, noise.Shape[0], nameof(classLabels));
        Generator.SetTrainingMode(false);
        return Generator.Predict(Engine.TensorConcatenate(new[] { noise, classLabels }, axis: 1));
    }

    /// <summary>
    /// The projection discriminator's logits for images paired with their classes.
    /// </summary>
    /// <param name="images">The images, [batch, channels, height, width].</param>
    /// <param name="classLabels">One-hot classes, [batch, NumClasses].</param>
    /// <returns>The logits ψ(φ(x)) + ⟨embed(y), φ(x)⟩, [batch, 1].</returns>
    public Tensor<T> DiscriminateConditional(Tensor<T> images, Tensor<T> classLabels)
    {
        ValidateLabels(classLabels, images.Rank == 3 ? 1 : images.Shape[0], nameof(classLabels));
        Discriminator.SetTrainingMode(false);
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            return DiscriminatorBody.Forward(images, classLabels);
    }

    /// <summary>
    /// Creates one-hot class labels, [batchSize, NumClasses], all naming <paramref name="classIndex"/>.
    /// </summary>
    public Tensor<T> CreateOneHotLabels(int batchSize, int classIndex)
    {
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");
        if (classIndex < 0 || classIndex >= _numClasses)
            throw new ArgumentOutOfRangeException(nameof(classIndex), classIndex,
                $"Class index must be between 0 and {_numClasses - 1} (inclusive).");
        var classIndices = new Tensor<int>(new[] { batchSize });
        classIndices.Fill(classIndex);
        return Engine.TensorOneHot<T>(classIndices, _numClasses);
    }

    /// <summary>
    /// Performs one class-conditional training step with the hinge loss of Brock et al. 2019 (section 3): the
    /// discriminator on mean relu(1 − D(x, y)) + mean relu(1 + D(G(z, y'), y')), then the generator on
    /// −mean D(G(z, y'), y') with the discriminator fixed.
    /// </summary>
    /// <param name="realImages">Real images, [batch, channels, height, width].</param>
    /// <param name="realLabels">One-hot classes of the real images, [batch, NumClasses].</param>
    /// <param name="noise">Latent rows, [batch, LatentSize].</param>
    /// <param name="fakeLabels">One-hot classes to generate, [batch, NumClasses].</param>
    /// <returns>The discriminator and generator losses.</returns>
    public (T discriminatorLoss, T generatorLoss) TrainStep(
        Tensor<T> realImages,
        Tensor<T> realLabels,
        Tensor<T> noise,
        Tensor<T> fakeLabels)
    {
        Guard.NotNull(realImages);
        Guard.NotNull(realLabels);
        Guard.NotNull(noise);
        Guard.NotNull(fakeLabels);
        int batchSize = realImages.Shape[0];
        if (noise.Rank != 2 || noise.Shape[0] != batchSize || noise.Shape[1] != _latentSize)
            throw new ArgumentException(
                $"noise must be [{batchSize},{_latentSize}], got [{string.Join(",", noise._shape)}].", nameof(noise));
        ValidateLabels(realLabels, batchSize, nameof(realLabels));
        ValidateLabels(fakeLabels, batchSize, nameof(fakeLabels));

        _pendingStep = (realImages, realLabels, noise, fakeLabels);
        try
        {
            Train(noise, realImages);
        }
        finally
        {
            _pendingStep = null;
        }

        return (_lastConditionalDiscriminatorLoss, _lastConditionalGeneratorLoss);
    }

    [Scratch]
    private (Tensor<T> RealImages, Tensor<T> RealLabels, Tensor<T> Noise, Tensor<T> FakeLabels)? _pendingStep;
    private T _lastConditionalDiscriminatorLoss = MathHelper.GetNumericOperations<T>().Zero;
    private T _lastConditionalGeneratorLoss = MathHelper.GetNumericOperations<T>().Zero;

    private void ValidateLabels(Tensor<T> labels, int batchSize, string name)
    {
        Guard.NotNull(labels);
        if (labels.Rank != 2 || labels.Shape[0] != batchSize || labels.Shape[1] != _numClasses)
            throw new ArgumentException(
                $"{name} must be one-hot [{batchSize},{_numClasses}], got [{string.Join(",", labels._shape)}].", name);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A <see cref="TrainStep"/> call trains the class-conditional hinge objectives below. A plain
    /// <c>Train(noise, images)</c> carries no classes and takes the base GAN's unconditional step.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (_pendingStep is not { } step) return null;

        Generator.SetTrainingMode(true);
        Discriminator.SetTrainingMode(true);
        var body = DiscriminatorBody;
        var generatorInput = Engine.TensorConcatenate(new[] { step.Noise, step.FakeLabels }, axis: 1);
        var fakeImages = Generator.ForwardForTrainingDetached(generatorInput);

        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { step.RealImages, step.RealLabels, fakeImages, step.FakeLabels },
                data => Engine.TensorAdd(
                    HingeMean(body.Forward(data[0], data[1]), real: true),
                    HingeMean(body.Forward(data[2], data[3]), real: false)))
            {
                Network = Discriminator,
                Optimizer = DiscriminatorOptimizer,
                OnLoss = loss => _lastConditionalDiscriminatorLoss = loss,
            },
            new Training.TrainingObjective<T>(
                () => { Generator.SetTrainingMode(true); return new[] { generatorInput }; },
                data =>
                {
                    var classes = Engine.TensorSlice(data[0], new[] { 0, _latentSize },
                        new[] { data[0].Shape[0], _numClasses });
                    var generated = Generator.ForwardForTraining(data[0]);
                    // The discriminator scores the samples with its weights fixed (inference mode: its running
                    // statistics and power-iteration vectors stay as the discriminator step left them).
                    bool discriminatorWasTraining = Discriminator.IsTrainingMode;
                    Discriminator.SetTrainingMode(false);
                    try
                    {
                        var scores = body.Forward(generated, classes);
                        return Engine.TensorNegate(Engine.ReduceMean(scores, new[] { 0, 1 }, keepDims: false));
                    }
                    finally
                    {
                        Discriminator.SetTrainingMode(discriminatorWasTraining);
                    }
                })
            {
                Network = (NeuralNetworkBase<T>)Generator,
                Optimizer = GeneratorOptimizer,
                OnLoss = loss =>
                {
                    _lastConditionalGeneratorLoss = loss;
                    LastLoss = loss;
                },
            },
        };
    }

    /// <summary>The hinge terms: mean relu(1 − s) for real samples, mean relu(1 + s) for generated ones.</summary>
    private Tensor<T> HingeMean(Tensor<T> scores, bool real)
    {
        var margin = real ? Engine.TensorNegate(scores) : scores;
        var hinge = Engine.ReLU(Engine.TensorAddScalar(margin, NumOps.One));
        return Engine.ReduceMean(hinge, new[] { 0, 1 }, keepDims: false);
    }


    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "BigGAN",
            Version = "1.0",
            AdditionalInfo = new Dictionary<string, object>
            {
                ["ModelType"] = "BigGAN",
                ["LatentSize"] = _latentSize,
                ["NumClasses"] = _numClasses,
                ["ClassEmbeddingDim"] = _classEmbeddingDim,
                ["ImageChannels"] = _imageChannels,
                ["ImageHeight"] = _imageHeight,
                ["ImageWidth"] = _imageWidth,
                ["GeneratorChannels"] = _generatorChannels,
                ["DiscriminatorChannels"] = _discriminatorChannels,
                ["UseTruncation"] = UseTruncation,
                ["UseSpectralNormalization"] = UseSpectralNormalization,
                ["UseSelfAttention"] = UseSelfAttention
            }
        };

        metadata.SetProperty("ModelType", "BigGAN");
        metadata.SetProperty("LatentSize", _latentSize);
        metadata.SetProperty("NumClasses", _numClasses);
        metadata.SetProperty("ClassEmbeddingDim", _classEmbeddingDim);
        metadata.SetProperty("ImageChannels", _imageChannels);
        metadata.SetProperty("ImageHeight", _imageHeight);
        metadata.SetProperty("ImageWidth", _imageWidth);
        metadata.SetProperty("TruncationThreshold", TruncationThreshold);

        return metadata;
    }
}
