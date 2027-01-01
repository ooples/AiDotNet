using System.IO;
using AiDotNet.Video.Enhancement;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video;

/// <summary>
/// Real-ESRGAN (Real Enhanced Super-Resolution GAN) for image and video super-resolution.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Real-ESRGAN is a practical super-resolution model that uses:
/// - RRDB (Residual in Residual Dense Block) generator for deep feature extraction
/// - U-Net discriminator for adversarial training
/// - Combined loss: L1 (pixel) + Perceptual (VGG) + GAN (adversarial)
/// - Second-order degradation model for realistic training data
/// </para>
/// <para>
/// <b>For Beginners:</b> Real-ESRGAN upscales images and video frames to higher resolution
/// while adding realistic details. It's one of the most practical super-resolution models.
///
/// The network works by:
/// 1. Extracting deep features from low-resolution input using RRDB blocks
/// 2. Upsampling with nearest-neighbour doubling and convolutions
/// 3. Training with adversarial loss to add realistic textures
/// 4. Using perceptual loss to ensure visual quality
///
/// Example usage:
/// <code>
/// // Create architectures
/// var generatorArch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 128, inputWidth: 128, inputDepth: 3);
/// var discriminatorArch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3);
///
/// // Create model with 4x upscaling
/// var model = new RealESRGAN&lt;double&gt;(
///     generatorArch, discriminatorArch,
///     InputType.ThreeDimensional,
///     new RealESRGANOptions { ScaleFactor = 4 });
///
/// // Train
/// var (dLoss, gLoss) = model.TrainStep(lowResImages, highResTargets);
///
/// // Inference
/// var highRes = model.Upscale(lowResImage);
/// </code>
/// </para>
/// <para>
/// Networks and training follow the authors' release (xinntao/Real-ESRGAN: options/train_realesrgan_x4plus.yml,
/// realesrgan/models/realesrgan_model.py). Images are in [0, 1]. The generator steps first, on an L1 loss and a VGG19
/// perceptual loss against the unsharp-masked target plus 0.1 times the GAN loss; the discriminator then scores the
/// target itself and the output of that same step. Prediction uses a 0.999 moving average of the generator's weights;
/// <see cref="Generator"/> holds the weights being trained.
/// </para>
/// <para>
/// The release starts from the L1-trained Real-ESRNet and an ImageNet-pretrained VGG19. Here all networks start from
/// their initializations, so load pretrained weights for both before relying on the perceptual loss, or set
/// <see cref="RealESRGANOptions.PerceptualLambda"/> to 0, which leaves the VGG19 out.
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution
/// with Pure Synthetic Data", ICCV 2021. https://arxiv.org/abs/2107.10833
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data",
    "https://arxiv.org/abs/2107.10833",
    Year = 2021,
    Authors = "Xintao Wang, Liangbin Xie, Chao Dong, Ying Shan")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta2 = 0.99, ReferenceBatchSize = 48, Component = "generator",
                Source = "Wang et al. 2021, Training details; options/train_realesrgan_x4plus.yml: generator Adam lr 1e-4, "
                        + "betas (0.9, 0.99), batch 48, 400k iterations, no schedule.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta2 = 0.99, ReferenceBatchSize = 48, Component = "discriminator",
                Source = "options/train_realesrgan_x4plus.yml: discriminator Adam lr 1e-4, betas (0.9, 0.99).")]
public partial class RealESRGAN<T> : VideoSuperResolutionBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    private readonly RealESRGANOptions _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this Real-ESRGAN uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// The ONNX inference session for the generator model.
    /// </summary>
    private readonly InferenceSession? _onnxSession;

    /// <summary>
    /// Path to the ONNX model file.
    /// </summary>
    private readonly string? _onnxModelPath;

    #endregion

    #region Native Mode Fields

    // Named after the constructor's parameters, so a clone replays the native constructor with them.
    private readonly NeuralNetworkArchitecture<T>? _generatorArchitecture;
    private readonly NeuralNetworkArchitecture<T>? _discriminatorArchitecture;
    private readonly InputType _inputType;

    /// <summary>
    /// The optimizer the caller supplied for the generator, or null. A copy replaces it with its own.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _generatorOptimizer;

    /// <summary>
    /// The optimizer the caller supplied for the discriminator, or null. A copy replaces it with its own.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _discriminatorOptimizer;

    /// <summary>
    /// The combined loss function for Real-ESRGAN training.
    /// </summary>
    private readonly RealESRGANLoss<T>? _realESRGANLoss;

    /// <summary>
    /// Coefficient for the L1 (pixel-wise) loss.
    /// </summary>
    private readonly double _l1Lambda;

    /// <summary>
    /// Coefficient for the perceptual (VGG) loss.
    /// </summary>
    private readonly double _perceptualLambda;

    /// <summary>
    /// Coefficient for the GAN (adversarial) loss.
    /// </summary>
    private readonly double _ganLambda;

    /// <summary>
    /// The upscaling factor (1, 2, 4, or 8).
    /// </summary>
    private readonly int _scaleFactor;

    /// <summary>
    /// Number of RRDB blocks in the generator.
    /// </summary>
    private readonly int _numRRDBBlocks;

    /// <summary>
    /// Number of feature channels.
    /// </summary>
    private readonly int _numFeatures;

    /// <summary>
    /// Residual scaling factor for training stability.
    /// </summary>
    private readonly double _residualScale;

    /// <summary>
    /// Loss values from the last training step for monitoring.
    /// </summary>
    private readonly List<T> _generatorLosses = [];

    /// <summary>
    /// Stores the last discriminator loss for diagnostics.
    /// </summary>
    private T _lastDiscriminatorLoss;

    /// <summary>
    /// Stores the last generator loss for diagnostics.
    /// </summary>
    private T _lastGeneratorLoss;

    #endregion

    #region Properties

    /// <summary>
    /// Gets whether this model uses native mode (true) or ONNX mode (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Native mode allows training and uses pure C# layers.
    /// ONNX mode loads a pre-trained model for inference only.
    /// </para>
    /// </remarks>
    public bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets whether training is supported (only in native mode).
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the RRDB-Net generator network that produces super-resolved images.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The generator uses Residual in Residual Dense Blocks (RRDB) for deep feature
    /// extraction, followed by nearest-neighbour upsampling with convolutions. This architecture is highly
    /// effective for super-resolution tasks.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The generator is the main network that takes your
    /// low-resolution image and outputs the high-resolution version.
    /// Only available in native mode.
    /// </para>
    /// </remarks>
    public RRDBNetGenerator<T>? Generator { get; private set; }

    /// <summary>
    /// Gets the U-Net discriminator network that judges image quality.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Real-ESRGAN uses a U-Net discriminator that provides per-pixel feedback,
    /// which helps generate more detailed and realistic textures compared to
    /// standard discriminators that only provide a single real/fake score.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The discriminator learns to tell the difference between
    /// real high-resolution images and generated ones. This adversarial training
    /// helps the generator create more realistic outputs.
    /// Only available in native mode.
    /// </para>
    /// </remarks>
    public UNetDiscriminator<T>? Discriminator { get; private set; }

    /// <summary>
    /// Gets the generator, throwing if not initialized (native mode only).
    /// </summary>
    private RRDBNetGenerator<T> GeneratorRequired =>
        Generator ?? throw new InvalidOperationException("Generator is not initialized. Ensure native mode is active.");

    /// <summary>
    /// Gets the discriminator, throwing if not initialized (native mode only).
    /// </summary>
    private UNetDiscriminator<T> DiscriminatorRequired =>
        Discriminator ?? throw new InvalidOperationException("Discriminator is not initialized. Ensure native mode is active.");

    /// <summary>
    /// Gets the upscaling factor for this model.
    /// </summary>
    public int UpscaleFactor => _scaleFactor;

    /// <summary>
    /// Gets the last discriminator loss value.
    /// </summary>
    public T LastDiscriminatorLoss => _lastDiscriminatorLoss;

    /// <summary>
    /// Gets the last generator loss value.
    /// </summary>
    public T LastGeneratorLoss => _lastGeneratorLoss;

    #endregion

    #region Guards

    /// <summary>
    /// Throws if the model is running in ONNX mode where native operations are not supported.
    /// </summary>
    private void ThrowIfOnnxMode()
    {
        if (!_useNativeMode)
        {
            throw new InvalidOperationException(
                $"{nameof(RealESRGAN<T>)} does not support this operation in ONNX inference mode. " +
                "Use native mode for training, serialization, and parameter updates.");
        }
    }

    /// <summary>
    /// Throws if the native-mode components (Generator, Discriminator, loss) have not been initialized.
    /// </summary>
    private void ThrowIfNativeModeUnavailable()
    {
        ThrowIfOnnxMode();

        if (Generator is null || Discriminator is null || _realESRGANLoss is null)
        {
            throw new InvalidOperationException(
                $"{nameof(RealESRGAN<T>)} native-mode components are not initialized. " +
                "Ensure the model was constructed in native mode with valid generator and discriminator architectures.");
        }
    }

    #endregion

    #region Constructors

    /// <summary>
    /// Validates constructor arguments and throws if null (called before base constructor).
    /// </summary>
    private static NeuralNetworkArchitecture<T> ValidateAndGetArchitecture(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType)
    {
        if (generatorArchitecture is null)
            throw new ArgumentNullException(nameof(generatorArchitecture), "Generator architecture cannot be null.");
        if (discriminatorArchitecture is null)
            throw new ArgumentNullException(nameof(discriminatorArchitecture), "Discriminator architecture cannot be null.");

        return CreateRealESRGANArchitecture(generatorArchitecture, inputType);
    }

    /// <summary>
    /// Creates the combined Real-ESRGAN architecture from generator and discriminator architectures.
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateRealESRGANArchitecture(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        InputType inputType)
    {
        if (inputType == InputType.ThreeDimensional)
        {
            return new NeuralNetworkArchitecture<T>(
                inputType: inputType,
                taskType: NeuralNetworkTaskType.Generative,
                complexity: NetworkComplexity.Deep,
                inputSize: 0,
                inputHeight: generatorArchitecture.InputHeight,
                inputWidth: generatorArchitecture.InputWidth,
                inputDepth: generatorArchitecture.InputDepth,
                outputSize: generatorArchitecture.OutputSize,
                layers: null);
        }

        return new NeuralNetworkArchitecture<T>(
            inputType: inputType,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Deep,
            inputSize: generatorArchitecture.InputSize,
            outputSize: generatorArchitecture.OutputSize);
    }

    /// <summary>
    /// Initializes a new instance of the Real-ESRGAN class.
    /// </summary>
    /// <param name="generatorArchitecture">Architecture for the RRDB-Net generator.</param>
    /// <param name="discriminatorArchitecture">Architecture for the U-Net discriminator.</param>
    /// <param name="inputType">The type of input data (typically ThreeDimensional for images).</param>
    /// <param name="generatorOptimizer">Optional optimizer for the generator. Default: Adam with lr=0.0001, beta2=0.99.</param>
    /// <param name="discriminatorOptimizer">Optional optimizer for the discriminator. Default: Adam with lr=0.0001, beta2=0.99.</param>
    /// <param name="scaleFactor">Upscaling factor. Default: 4 (4x super-resolution).</param>
    /// <param name="numRRDBBlocks">Number of RRDB blocks in generator. Default: 23 (Real-ESRGAN standard).</param>
    /// <param name="numFeatures">Number of feature channels. Default: 64.</param>
    /// <param name="residualScale">Residual scaling factor. Default: 0.2 (Real-ESRGAN standard).</param>
    /// <param name="l1Lambda">L1 loss coefficient. Default: 1.0 (from Real-ESRGAN paper).</param>
    /// <param name="perceptualLambda">Perceptual loss coefficient. Default: 1.0 (from Real-ESRGAN paper).</param>
    /// <param name="ganLambda">GAN loss coefficient. Default: 0.1 (from Real-ESRGAN paper).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a Real-ESRGAN model with sensible defaults:
    /// <code>
    /// var model = new RealESRGAN&lt;double&gt;(generatorArch, discriminatorArch, InputType.ThreeDimensional);
    /// </code>
    ///
    /// Or customize for your needs:
    /// <code>
    /// // 2x upscaling with fewer blocks (faster but lower quality)
    /// var model = new RealESRGAN&lt;double&gt;(
    ///     generatorArch, discriminatorArch, InputType.ThreeDimensional,
    ///     scaleFactor: 2, numRRDBBlocks: 16);
    /// </code>
    /// </para>
    /// <para>
    /// The default values are from the Real-ESRGAN paper and work well for most use cases.
    /// </para>
    /// </remarks>
    public RealESRGAN(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType,
        RealESRGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null)
        : base(ValidateAndGetArchitecture(generatorArchitecture, discriminatorArchitecture, inputType),
               new RealESRGANLoss<T>((options?.L1Lambda ?? 1.0), (options?.PerceptualLambda ?? 1.0), (options?.GanLambda ?? 0.1)))
    {
        _options = options ?? new RealESRGANOptions();
        _options.Validate();
        Options = _options;
        // Validate numeric inputs (null validation already done in ValidateAndGetArchitecture)
        if (_options.ScaleFactor < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.ScaleFactor), _options.ScaleFactor, "Scale factor must be at least 1.");
        if (_options.NumRRDBBlocks < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumRRDBBlocks), _options.NumRRDBBlocks, "Number of RRDB blocks must be at least 1.");
        if (_options.NumFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumFeatures), _options.NumFeatures, "Number of features must be at least 1.");
        if (_options.L1Lambda < 0)
            throw new ArgumentOutOfRangeException(nameof(_options.L1Lambda), _options.L1Lambda, "L1 lambda must be non-negative.");
        if (_options.PerceptualLambda < 0)
            throw new ArgumentOutOfRangeException(nameof(_options.PerceptualLambda), _options.PerceptualLambda, "Perceptual lambda must be non-negative.");
        if (_options.GanLambda < 0)
            throw new ArgumentOutOfRangeException(nameof(_options.GanLambda), _options.GanLambda, "GAN lambda must be non-negative.");

        // Set native mode
        _useNativeMode = true;
        _generatorArchitecture = generatorArchitecture;
        _discriminatorArchitecture = discriminatorArchitecture;
        _inputType = inputType;

        // Store configuration
        _scaleFactor = _options.ScaleFactor;
        ScaleFactor = _options.ScaleFactor;
        _numRRDBBlocks = _options.NumRRDBBlocks;
        _numFeatures = _options.NumFeatures;
        _residualScale = _options.ResidualScale;
        _l1Lambda = _options.L1Lambda;
        _perceptualLambda = _options.PerceptualLambda;
        _ganLambda = _options.GanLambda;

        // Initialize loss diagnostics
        _lastDiscriminatorLoss = NumOps.Zero;
        _lastGeneratorLoss = NumOps.Zero;

        // Create loss function
        _realESRGANLoss = new RealESRGANLoss<T>(_options.L1Lambda, _options.PerceptualLambda, _options.GanLambda);

        // Create RRDBNet generator (the proper ESRGAN generator architecture)
        // — generator is lazy on spatial dims, only channel counts matter at ctor time.
        int inputChannels = generatorArchitecture.InputDepth > 0 ? generatorArchitecture.InputDepth : 3;
        int outputChannels = 3; // RGB output

        Generator = new RRDBNetGenerator<T>(
            inputChannels: inputChannels,
            outputChannels: outputChannels,
            numFeatures: _options.NumFeatures,
            growthChannels: 32, // ESRGAN paper default
            numRRDBBlocks: _options.NumRRDBBlocks,
            scale: _options.ScaleFactor,
            residualScale: _options.ResidualScale);

        // Create U-Net discriminator (lazy on input H/W and channel count).
        Discriminator = new UNetDiscriminator<T>(
            numChannels: 64,
            numBlocks: 3);

        _generatorOptimizer = generatorOptimizer;
        _discriminatorOptimizer = discriminatorOptimizer;
        _generatorStepOptimizer = generatorOptimizer
            ?? PaperOptimizerFactory.VerifyHandBuilt(this, CreatePaperAdam(), "generator");
        _discriminatorStepOptimizer = discriminatorOptimizer
            ?? PaperOptimizerFactory.VerifyHandBuilt(this, CreatePaperAdam(), "discriminator");
        _average = new ParameterAverage<T>(EmaMomentum);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a Real-ESRGAN model using a pretrained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pretrained Real-ESRGAN ONNX model.</param>
    /// <param name="scaleFactor">Upscaling factor of the pretrained model. Default: 4.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained Real-ESRGAN model
    /// in ONNX format. This is the fastest way to use Real-ESRGAN for inference without training.
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;float&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 128, inputWidth: 128, inputDepth: 3);
    /// var model = new RealESRGAN&lt;float&gt;(arch, "realesrgan_x4.onnx");
    /// var highRes = model.Upscale(lowResImage);
    /// </code>
    ///
    /// Note: Training is not supported in ONNX mode. Use the native constructor for training.
    /// </para>
    /// <para>
    /// Pretrained ONNX models can be downloaded from:
    /// - https://github.com/xinntao/Real-ESRGAN (official)
    /// - Hugging Face model hub
    /// </para>
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public RealESRGAN(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        RealESRGANOptions? options = null)
        : base(architecture: architecture, new MeanAbsoluteErrorLoss<T>())
    {
        _options = options ?? new RealESRGANOptions();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"Real-ESRGAN ONNX model not found: {onnxModelPath}");
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        if (_options.ScaleFactor < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.ScaleFactor), _options.ScaleFactor, "Scale factor must be at least 1.");

        // Set ONNX mode
        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        _scaleFactor = _options.ScaleFactor;
        ScaleFactor = _options.ScaleFactor;

        // Set defaults for other fields (not used in ONNX mode)
        _numRRDBBlocks = _options.NumRRDBBlocks;
        _numFeatures = _options.NumFeatures;
        _residualScale = _options.ResidualScale;
        _l1Lambda = _options.L1Lambda;
        _perceptualLambda = _options.PerceptualLambda;
        _ganLambda = _options.GanLambda;
        _lastDiscriminatorLoss = NumOps.Zero;
        _lastGeneratorLoss = NumOps.Zero;

        // Load ONNX model
        try
        {
            _onnxSession = new InferenceSession(onnxModelPath);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load ONNX model: {ex.Message}", ex);
        }

        InitializeLayers();
    }

    #endregion

    #region Training

    /// <summary>
    /// Performs one training step for Real-ESRGAN.
    /// </summary>
    /// <param name="lowResImages">Low-resolution input images.</param>
    /// <param name="highResTargets">High-resolution target images.</param>
    /// <returns>Tuple of (discriminator loss, generator loss).</returns>
    /// <remarks>
    /// <para>
    /// This method performs one complete training iteration:
    /// 1. Generate super-resolved images from low-res input
    /// 2. Train discriminator to distinguish real from generated
    /// 3. Train generator to fool discriminator and minimize reconstruction loss
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Call this method repeatedly during training:
    /// <code>
    /// for (int epoch = 0; epoch &lt; numEpochs; epoch++)
    /// {
    ///     foreach (var batch in dataLoader)
    ///     {
    ///         var (dLoss, gLoss) = model.TrainStep(batch.LowRes, batch.HighRes);
    ///         Console.WriteLine($"D Loss: {dLoss:F4}, G Loss: {gLoss:F4}");
    ///     }
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public (T discriminatorLoss, T generatorLoss) TrainStep(Tensor<T> lowResImages, Tensor<T> highResTargets)
    {
        ThrowIfNativeModeUnavailable();
        if (lowResImages is null)
            throw new ArgumentNullException(nameof(lowResImages));
        if (highResTargets is null)
            throw new ArgumentNullException(nameof(highResTargets));

        Train(lowResImages, highResTargets);

        return (_lastDiscriminatorLoss, _lastGeneratorLoss);
    }

    // Kept apart from the constructor's arguments: a clone is built from those, and must not share these moments.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _generatorStepOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _discriminatorStepOptimizer;

    // The constructor of a copy receives the optimizers the caller supplied to the source. They hold the source's
    // moments and step count, so the copy trains with new ones of the same type and settings.
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        bool shared = ReferenceEquals(_generatorOptimizer, _discriminatorOptimizer);
        if (_generatorOptimizer is not null)
            _generatorStepOptimizer = _generatorOptimizer = OwnCopyOf(_generatorOptimizer);
        if (_discriminatorOptimizer is not null)
            _discriminatorStepOptimizer = _discriminatorOptimizer = shared ? _generatorOptimizer : OwnCopyOf(_discriminatorOptimizer);

        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> OwnCopyOf(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> supplied)
            => (IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>)AiDotNet.Models.CloneEngine.RebuildOptimizer(supplied, this);
    }

    // Both steps run the discriminator, whose spectral normalization refines its vectors on every training forward; a
    // compiled plan would replay the ones it was traced with.
    private const string UncompiledStepReason = "the discriminator's spectral normalization refines its vectors outside the tape";

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperAdam()
        => new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = 1e-4,
            Beta1 = 0.9,
            Beta2 = 0.99,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            UseAMSGrad = false,
            // The reference training does not clip.
            EnableGradientClipping = false,
        });

    // The release's ema_decay of 0.999.
    private const double EmaMomentum = 0.001;

    // USMSharp() and its defaults: weight 0.5, radius 50 (an odd kernel of 51), threshold 10.
    private const double UnsharpWeight = 0.5;
    private const int UnsharpKernelSize = 51;
    private const double UnsharpThreshold = 10;

    private readonly ParameterAverage<T>? _average;
    private Vgg19PerceptualBlock<T>? _vgg;

    // The generator's output from the step's generator objective, detached, which the discriminator step scores.
    private Tensor<T>? _lastFake;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Prediction evaluates with the averaged weights, which the parameter vector does not carry.
        state.Declare(nameof(RealESRGAN<T>) + ".EmaWeights", () => _average?.ToVector(), restored => _average?.Restore(restored));
    }

    /// <inheritdoc/>
    // Prediction uses the average of the trained weights.
    private protected override bool StepHooksChangeTraining => _average is not null;

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes()
    {
        if (LayerShapesResolved || Generator is null || Discriminator is null) return;
        // VGG19 halves its input four times.
        Generator.ResolveFromShape(new[] { Generator.GetInputShape()[0], 16, 16 });
        Discriminator.ResolveFromShape(new[] { 3, 16, 16 });
        if (_vgg is not null)
        {
            using var _ = new NoGradScope<T>();
            var image = new Tensor<T>(new[] { 1, 3, 16, 16 });
            _vgg.Loss(Engine, Layers, image, image);
        }

        MarkLayerShapesResolved();
    }

    // The gradient passes through the discriminator, but only the generator's parameters step.
    private TrainingObjective<T> GeneratorObjective(Tensor<T> lowRes, Tensor<T> sharpHighRes)
        => new(
            new[] { lowRes, sharpHighRes },
            data =>
            {
                var output = ProcessThroughGenerator(data[0]);
                _lastFake = Engine.StopGradient(output);
                var target = MatchTarget(data[1], output);
                var images = AsImages(output);
                var loss = (_realESRGANLoss ?? throw new InvalidOperationException("RealESRGAN loss not initialized."))
                    .ComputeTapeLoss(output, target);
                if (_vgg is not null)
                {
                    var perceptual = _vgg.Loss(Engine, Layers, images, AsImages(target));
                    loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(perceptual, NumOps.FromDouble(_perceptualLambda)));
                }

                var adversarial = VanillaGanLoss(DiscriminatorRequired.Forward(images), targetIsReal: true);
                return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(adversarial, NumOps.FromDouble(_ganLambda)));
            })
        {
            Optimizer = _generatorStepOptimizer,
            EagerReason = UncompiledStepReason,
            Parameters = () => ParametersOf(GeneratorRequired),
        };

    // The discriminator scores the target, not sharpened, as real and the output of the generator's step as fake.
    private TrainingObjective<T> DiscriminatorObjective(Tensor<T> highRes)
        => new(
            () =>
            {
                var fake = _lastFake ?? throw new InvalidOperationException("The generator step did not run.");
                return new[] { AsImages(MatchTarget(highRes, fake)), AsImages(fake) };
            },
            data => Engine.TensorAdd(
                VanillaGanLoss(DiscriminatorRequired.Forward(data[0]), targetIsReal: true),
                VanillaGanLoss(DiscriminatorRequired.Forward(data[1]), targetIsReal: false)))
        {
            Optimizer = _discriminatorStepOptimizer,
            EagerReason = UncompiledStepReason,
            Parameters = () => ParametersOf(DiscriminatorRequired),
        };

    private Tensor<T> Sharpened(Tensor<T> target)
    {
        // The mask works on images in [0, 1] and clips to them, so another scale would be cut off without a word.
        var span = target.Data.Span;
        if (typeof(T) == typeof(float))
        {
            ref float fRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                float v = System.Runtime.CompilerServices.Unsafe.Add(ref fRef, i);
                if (v < -1e-6f || v > 1f + 1e-6f)
                    throw new ArgumentException("RealESRGAN trains on images in [0, 1]; the target has values outside that range.", nameof(target));
            }
        }
        else if (typeof(T) == typeof(double))
        {
            ref double dRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                double v = System.Runtime.CompilerServices.Unsafe.Add(ref dRef, i);
                if (v < -1e-6 || v > 1.0 + 1e-6)
                    throw new ArgumentException("RealESRGAN trains on images in [0, 1]; the target has values outside that range.", nameof(target));
            }
        }
        else
        {
            var values = ConversionsHelper.ToDoubles<T>(span);
            if (values.Length > 0 && (values.Min() < -1e-6 || values.Max() > 1 + 1e-6))
                throw new ArgumentException("RealESRGAN trains on images in [0, 1]; the target has values outside that range.", nameof(target));
        }
        return RealBasicVsrCore<T>.UnsharpMask(target, UnsharpWeight, UnsharpKernelSize, UnsharpThreshold);
    }

    private static IReadOnlyList<Tensor<T>> ParametersOf(ILayer<T> network)
        => TapeTrainingStep<T>.CollectParameters(new[] { network }, structureVersion: -1);

    // Binary cross-entropy on the discriminator's logits: softplus(-x) for real, softplus(x) for fake, which stays
    // finite where log(sigmoid(x)) does not.
    private Tensor<T> VanillaGanLoss(Tensor<T> logits, bool targetIsReal)
    {
        var softplus = Engine.Softplus(targetIsReal ? Engine.TensorNegate(logits) : logits);
        return Engine.ReduceMean(softplus, Enumerable.Range(0, softplus.Rank).ToArray(), keepDims: false);
    }

    // The target in the output's shape; the two may differ in leading dimensions of size 1.
    private Tensor<T> MatchTarget(Tensor<T> target, Tensor<T> output)
    {
        if (target.Rank < 2 || !WithoutLeadingOnes(target._shape).SequenceEqual(WithoutLeadingOnes(output._shape)))
        {
            throw new TensorShapeMismatchException(
                $"Shape mismatch in RealESRGAN: the target [{string.Join(", ", target._shape)}] does not match " +
                $"the upscaled output [{string.Join(", ", output._shape)}].");
        }

        return Engine.Reshape(target, output._shape);

        static IEnumerable<int> WithoutLeadingOnes(int[] shape) => shape.SkipWhile(size => size == 1);
    }

    // [..., C, H, W] as a batch of images [N, C, H, W].
    private Tensor<T> AsImages(Tensor<T> frames)
    {
        int c = frames.Shape[frames.Rank - 3], h = frames.Shape[frames.Rank - 2], w = frames.Shape[frames.Rank - 1];
        return Engine.Reshape(frames, new[] { frames.Length / (c * h * w), c, h, w });
    }

    #endregion

    #region Inference

    /// <summary>
    /// Upscales a low-resolution image to high resolution.
    /// </summary>
    /// <param name="lowResImage">The low-resolution input image tensor.</param>
    /// <returns>The super-resolved high-resolution image tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this method after training to upscale images:
    /// <code>
    /// var highResImage = model.Upscale(lowResImage);
    /// </code>
    /// </para>
    /// </remarks>
    public override Tensor<T> Upscale(Tensor<T> lowResImage)
    {
        if (lowResImage is null)
            throw new ArgumentNullException(nameof(lowResImage));

        if (_useNativeMode)
        {
            // A loaded average belongs to weights the generator may not have built yet.
            if (_average is { HasAverage: true }) ResolveLazyLayerShapes();
            // The release evaluates its moving average of the generator.
            return _average is { HasAverage: true }
                ? _average.WithAverage(ParametersOf(GeneratorRequired), () => ProcessThroughGenerator(lowResImage))
                : ProcessThroughGenerator(lowResImage);
        }
        else
        {
            // ONNX mode: use ONNX inference session
            return PredictOnnx(lowResImage);
        }
    }

    /// <summary>
    /// Performs inference using the ONNX model.
    /// </summary>
    private Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // Convert input tensor to ONNX tensor format
        var inputData = TensorCopyHelper.CastLogical<T, float>(input).ToArray();

        // Create ONNX input tensor with shape [batch, channels, height, width]
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);

        // Get input name from model
        var inputMeta = _onnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        // Run inference
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        // Convert back to our tensor format
        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new Tensor<float>(outputTensor.ToDenseTensor().Buffer.ToArray(), [(int)outputTensor.Length])
            .Cast<T>().ToArray();

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Upscale(input);
    }

    /// <inheritdoc/>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        ThrowIfNativeModeUnavailable();

        // RealESRGANModel.optimize_parameters: generator, discriminator, moving average.
        ResolveLazyLayerShapes();
        // model_ema(0) copies the weights before the first step.
        if (_average is { HasAverage: false }) _average.Update(ParametersOf(GeneratorRequired));
        try
        {
            _lastGeneratorLoss = TrainDeclaredObjective(GeneratorObjective(input, Sharpened(expectedOutput)));
            _lastDiscriminatorLoss = TrainDeclaredObjective(DiscriminatorObjective(expectedOutput));
        }
        finally
        {
            _lastFake = null;
        }

        _average?.Update(ParametersOf(GeneratorRequired));

        _generatorLosses.Add(_lastGeneratorLoss);
        if (_generatorLosses.Count > 100)
            _generatorLosses.RemoveAt(0);

        return true;
    }

    #endregion

    #region Layer Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // Generator and Discriminator are held on their own; Layers holds the frozen VGG19 of the perceptual loss. A zero
        // weight leaves its 20 million parameters out.
        ClearLayers();
        _vgg = _useNativeMode && _perceptualLambda > 0 ? new Vgg19PerceptualBlock<T>(Layers) : null;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Processes a tensor that may have a batch dimension through the generator.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The generator takes [C,H,W] and [B,C,H,W]. Higher ranks run with their leading dimensions folded into the
    /// batch, and [H,W] runs as a single-channel image.
    /// </para>
    /// </remarks>
    private Tensor<T> ProcessThroughGenerator(Tensor<T> input)
    {
        ThrowIfNativeModeUnavailable();
        int rank = input.Rank;
        int expectedChannels = GeneratorRequired.GetInputShape()[0];
        int channels = rank >= 3 ? input.Shape[rank - 3] : 1;
        if (rank < 2 || channels != expectedChannels)
        {
            throw new TensorShapeMismatchException(
                $"Shape mismatch in RealESRGAN: expected [..., {expectedChannels}, height, width], " +
                $"but got [{string.Join(", ", input._shape)}].");
        }

        if (rank is 3 or 4)
            return RunGenerator(input);
        if (rank == 2)
            return RunGenerator(Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }));

        // Engine reshapes, not array copies: the gradient has to flow back through them.
        var output = RunGenerator(AsImages(input));
        var outputShape = input._shape.Take(rank - 3).Concat(output._shape.Skip(1)).ToArray();
        return Engine.Reshape(output, outputShape);
    }

    // Scales 2 and 1 fold the image into channels, so its sides must be multiples of 2 and 4. RealESRGANer.pre_process
    // extends the bottom and right edges by reflection and post_process cuts the extension off again.
    private Tensor<T> RunGenerator(Tensor<T> images)
    {
        int multiple = _scaleFactor == 1 ? 4 : _scaleFactor == 2 ? 2 : 1;
        int rank = images.Rank, height = images.Shape[rank - 2], width = images.Shape[rank - 1];
        var padded = ReflectEnd(ReflectEnd(images, rank - 2, multiple), rank - 1, multiple);
        var output = GeneratorRequired.Forward(padded);
        if (ReferenceEquals(padded, images)) return output;
        return Engine.TensorNarrow(
            Engine.TensorNarrow(output, rank - 2, 0, height * _scaleFactor), rank - 1, 0, width * _scaleFactor);
    }

    private Tensor<T> ReflectEnd(Tensor<T> images, int axis, int multiple)
    {
        int size = images.Shape[axis], missing = (multiple - size % multiple) % multiple;
        if (missing == 0) return images;
        if (missing >= size)
            throw new ArgumentException($"RealESRGAN at scale {_scaleFactor} needs images of at least {missing + 1} pixels a side; got {size}.");
        var parts = new Tensor<T>[missing + 1];
        parts[0] = images;
        for (int i = 1; i <= missing; i++) parts[i] = Engine.TensorNarrow(images, axis, size - 1 - i, 1);
        return Engine.TensorConcatenate(parts, axis);
    }

    /// <summary>
    /// Creates a tensor filled with a specified value for labels.
    /// </summary>
    private Tensor<T> CreateLabelTensor(int batchSize, T value)
    {
        var shape = new int[] { batchSize, 1 };
        var tensor = new Tensor<T>(shape);
        Engine.TensorFill(tensor, value);
        return tensor;
    }

    #endregion

    #region Serialization

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "RealESRGAN" },
            { "ScaleFactor", _scaleFactor },
            { "NumRRDBBlocks", _numRRDBBlocks },
            { "NumFeatures", _numFeatures },
            { "ResidualScale", _residualScale },
            { "L1Lambda", _l1Lambda },
            { "PerceptualLambda", _perceptualLambda },
            { "GANLambda", _ganLambda },
            { "UseNativeMode", _useNativeMode }
        };

        if (_useNativeMode && Generator != null && Discriminator != null)
        {
            additionalInfo["GeneratorParameters"] = GeneratorRequired.GetParameters().Length;
            additionalInfo["DiscriminatorParameters"] = DiscriminatorRequired.GetParameters().Length;
        }

        if (!_useNativeMode && _onnxModelPath != null)
        {
            additionalInfo["OnnxModelPath"] = _onnxModelPath;
        }

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region Base Class Abstract Methods

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames)
    {
        return NormalizeFrames(rawFrames);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return DenormalizeFrames(modelOutput);
    }

    #endregion

}
