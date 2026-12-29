using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

using System.Linq;

namespace AiDotNet.NeuralNetworks;

/// <summary>Gives each GAN component its own stream before its first layer allocates weights.</summary>
internal static class GanArchitectureSeed
{
    internal static int? Component(int? seed, string name) =>
        seed is int value ? AiDotNet.Helpers.FitSeed.Derive(value, name) : null;

    internal static NeuralNetworkArchitecture<T> Build<T>(int? seed, string name, Func<NeuralNetworkArchitecture<T>> build)
    {
        if (Component(seed, name) is not int derived) return build();

        // Constructor arguments build the eager layers before the parent network can read its
        // options. The wrapper also needs the same seed when it later resolves lazy layers.
        var previous = Layers.LayerInitializationSeedScope.CaptureScope();
        Layers.LayerInitializationSeedScope.ResumeSequence(RandomHelper.CreateSeededRandom(derived));
        try
        {
            var architecture = build();
            architecture.RandomSeed = derived;
            return architecture;
        }
        finally
        {
            Layers.LayerInitializationSeedScope.RestoreScope(previous);
        }
    }
}

/// <summary>
/// Represents a Generative Adversarial Network (GAN), a deep learning architecture that consists of two neural networks
/// (a generator and a discriminator) competing against each other in a zero-sum game.
/// </summary>
/// <remarks>
/// <para>
/// A Generative Adversarial Network (GAN) is a powerful machine learning architecture that uses two neural networks - 
/// a generator and a discriminator - that are trained simultaneously through adversarial training. The generator 
/// network learns to create realistic synthetic data samples (like images), while the discriminator network learns 
/// to distinguish between real data and the generator's synthetic outputs. As training progresses, the generator 
/// becomes better at creating realistic data, and the discriminator becomes better at distinguishing real from fake, 
/// pushing each other to improve in a competitive process.
/// </para>
/// <para>
/// A model file holds both networks and their running statistics. To resume training, save one
/// optimizer checkpoint for each network at the same step. Restore both optimizer states after
/// loading the model so that the next update uses the accumulated moments and step counters.
/// </para>
/// <para><b>For Beginners:</b> A GAN is like an art forger and an art detective competing against each other.
/// 
/// Think of it this way:
/// - The generator is like an art forger trying to create fake paintings that look real
/// - The discriminator is like an art detective trying to tell which paintings are real and which are fake
/// - As the forger gets better, the detective has to improve too
/// - As the detective gets better, the forger is forced to create more convincing fakes
/// - Eventually, the forger becomes so good that their fake paintings are nearly indistinguishable from real ones
/// 
/// This continuous competition drives both networks to improve, resulting in a generator that
/// can create remarkably realistic synthetic data like images, music, or text.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new GenerativeAdversarialNetworkOptions { };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 100 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
///     var generatorArchitecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 8);
///     var discriminatorArchitecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 1);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new GenerativeAdversarialNetwork&lt;float&gt;(
///         generatorArchitecture, discriminatorArchitecture,
///         inputType: InputType.OneDimensional))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Generative Adversarial Nets", "https://arxiv.org/abs/1406.2661", Year = 2014, Authors = "Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, Yoshua Bengio")]
public partial class GenerativeAdversarialNetwork<T> : ImageGeneratorModelLayoutBase<T>, IAuxiliaryLossLayer<T>
{

    // Generator then Discriminator are discovered as sub-network members, in declaration order,
    // which is the order this hook used and therefore the serialization order. Removed under AIDN082.
    private const double DefaultGanAdamLearningRate = 0.0002;
    private const double DefaultGanAdamBeta1 = 0.5;
    private const double DefaultGanAdamBeta2 = 0.999;

    private readonly GenerativeAdversarialNetworkOptions _options;

    /// <summary>
    /// Gets or sets the list of recent generator loss values for monitoring training progress.
    /// </summary>
    /// <value>A list of loss values from recent training iterations.</value>
    /// <remarks>
    /// <para>
    /// This list stores the loss values from recent generator training steps. It's used to monitor
    /// training progress, detect instabilities, and potentially adapt hyperparameters like the
    /// learning rate. The list is limited to a fixed size to focus on recent performance.
    /// </para>
    /// <para><b>For Beginners:</b> This tracks how well the generator is improving over time.
    /// 
    /// Think of generatorLosses as:
    /// - A record of how well the generator has been doing recently
    /// - If the losses are decreasing, the generator is improving
    /// - If they're increasing or unstable, something might be wrong
    /// - This history can be used to automatically adjust the training process
    /// 
    /// It's like keeping a score history for a sports team to track
    /// improvement and make coaching adjustments.
    /// </para>
    /// </remarks>
    private GeneratorLossHistory _generatorLosses = new GeneratorLossHistory();

    /// <summary>
    /// Gets the generator network that creates synthetic data.
    /// </summary>
    /// <value>A convolutional neural network that generates synthetic data.</value>
    /// <remarks>
    /// <para>
    /// The Generator is a neural network that takes random noise as input and produces synthetic data
    /// (such as images) as output. During training, it learns to create increasingly realistic data
    /// that can fool the Discriminator. In this implementation, it's specifically a convolutional
    /// neural network, which is well-suited for image generation tasks.
    /// </para>
    /// <para><b>For Beginners:</b> This is the "forger" network that creates fake data.
    /// 
    /// Think of the Generator as:
    /// - An artist creating paintings from random starting points
    /// - It takes random noise (like static) and shapes it into structured data
    /// - Its goal is to create outputs so realistic they fool the Discriminator
    /// - It improves by learning from the feedback of the Discriminator
    /// 
    /// For example, in an image generation task, the Generator might start by creating
    /// blurry, unrealistic images, but gradually learn to create sharp, detailed,
    /// and realistic images as training progresses.
    /// </para>
    /// </remarks>
    public NeuralNetworkBase<T> Generator { get; private set; }

    /// <summary>
    /// Gets the discriminator network that distinguishes between real and synthetic data.
    /// </summary>
    /// <value>A neural network that classifies data as real or synthetic.</value>
    /// <remarks>
    /// <para>
    /// The Discriminator is a neural network that takes data (either real or generated) as input
    /// and outputs a probability that the data is real. During training, it learns to better
    /// distinguish between real data and the Generator's synthetic data. The network type
    /// is chosen based on the input type (FeedForward for 1D, Convolutional for 3D, etc.).
    /// </para>
    /// <para><b>For Beginners:</b> This is the "detective" network that tries to spot fakes.
    ///
    /// Think of the Discriminator as:
    /// - An art expert examining paintings to determine if they're authentic
    /// - It analyzes data (like images) and gives a probability that it's real
    /// - Its goal is to correctly identify real data and detect generated fakes
    /// - It improves by learning from its mistakes
    ///
    /// For example, in an image generation task, the Discriminator essentially
    /// answers the question "Is this a real photograph or a computer-generated image?"
    /// and becomes increasingly sophisticated in its ability to tell the difference.
    /// </para>
    /// </remarks>
    public NeuralNetworkBase<T> Discriminator { get; private set; }

    // The loss function the caller chose for the scores, or null for binary cross-entropy.
    private readonly ILossFunction<T>? _lossFunction;

    private readonly int _discriminatorSteps;

    /// <summary>
    /// The optimizer used for updating generator parameters during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This optimizer handles the gradient-based parameter updates for the Generator network.
    /// By default, Adam optimizer is used, but any IGradientBasedOptimizer can be provided
    /// for customized training behavior.
    /// </para>
    /// <para><b>For Beginners:</b> This is the learning algorithm for the Generator.
    /// It decides how to adjust the Generator's internal values based on feedback from training.
    /// </para>
    /// </remarks>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _generatorOptimizer;

    /// <summary>
    /// The optimizer used for updating discriminator parameters during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This optimizer handles the gradient-based parameter updates for the Discriminator network.
    /// By default, Adam optimizer is used, but any IGradientBasedOptimizer can be provided
    /// for customized training behavior.
    /// </para>
    /// <para><b>For Beginners:</b> This is the learning algorithm for the Discriminator.
    /// It decides how to adjust the Discriminator's internal values based on feedback from training.
    /// </para>
    /// </remarks>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _discriminatorOptimizer;

    /// <summary>
    /// Gets the optimizer used for updating generator parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Provides access to the generator's optimizer for derived classes that need
    /// custom training logic.
    /// </para>
    /// </remarks>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GeneratorOptimizer => _generatorOptimizer;

    /// <summary>
    /// Gets the optimizer used for updating discriminator parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Provides access to the discriminator's optimizer for derived classes that need
    /// custom training logic.
    /// </para>
    /// </remarks>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> DiscriminatorOptimizer => _discriminatorOptimizer;

    /// <summary>
    /// Gets or sets whether gradient penalty (WGAN-GP) is enabled for training stability.
    /// </summary>
    private bool _useGradientPenalty = false;

    /// <summary>
    /// WGAN-GP penalty coefficient λ. Default 10.0 from Gulrajani et al. 2017 §4
    /// "Improved Training of Wasserstein GANs"; toggleable via
    /// <see cref="EnableGradientPenalty(bool, double)"/>.
    /// </summary>
    private double _gradientPenaltyLambda = 10.0;

    /// <summary>
    /// Gets or sets whether feature matching is enabled for generator training.
    /// </summary>
    /// <value><c>true</c> to enable feature matching. The default is <c>false</c>.</value>
    /// <remarks>
    /// <para>When this setting and <see cref="UseAuxiliaryLoss"/> are both enabled, the generator
    /// training step automatically adds the feature-matching term to the adversarial loss.
    /// It scales this term by <see cref="FeatureMatchingWeight"/> and <see cref="AuxiliaryLossWeight"/>.
    /// Use <see cref="ComputeFeatureMatchingLoss"/> for diagnostics. Adding its result to the training
    /// loss would count feature matching twice.</para>
    /// <para><b>For Beginners</b> Feature matching (Salimans et al., 2016) compares the average patterns
    /// the discriminator sees in real and generated samples. This gives the generator another way to
    /// improve even when the discriminator can easily tell the two batches apart.</para>
    /// </remarks>
    public bool UseFeatureMatching { get; set; } = false;

    /// <summary>
    /// Gets or sets the weight applied to the feature matching loss.
    /// </summary>
    /// <value>The multiplier for the feature matching loss component.</value>
    /// <remarks>
    /// <para>
    /// This weight balances the feature matching loss against the standard adversarial loss.
    /// Typical values range from 0.1 to 1.0. Higher values make the generator focus more on
    /// matching feature statistics rather than fooling the discriminator directly.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how much the generator focuses on feature matching.
    ///
    /// The weight determines:
    /// - How much to prioritize matching internal patterns vs. fooling the discriminator
    /// - Higher values mean more focus on feature matching
    /// - Lower values mean more focus on the adversarial objective
    /// - Typical values are around 0.1 to 1.0
    /// </para>
    /// </remarks>
    public double FeatureMatchingWeight { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the indices of discriminator layers to use for feature matching.
    /// If null, uses middle layers by default.
    /// </summary>
    /// <value>Array of layer indices, or null to use defaults.</value>
    /// <remarks>
    /// <para>
    /// Specifies which discriminator layers to extract features from for feature matching.
    /// Typically, intermediate layers (not too early, not too late) work best. If null,
    /// the implementation will automatically select appropriate middle layers.
    /// </para>
    /// <para><b>For Beginners:</b> This chooses which internal layers to compare.
    ///
    /// Layer selection matters:
    /// - Early layers capture low-level features (edges, textures)
    /// - Middle layers capture mid-level features (shapes, parts)
    /// - Late layers capture high-level features (object identity)
    /// - If not specified, sensible defaults are used automatically
    /// </para>
    /// </remarks>
    public int[]? FeatureMatchingLayers { get; set; } = null;

    /// <summary>
    /// Stores the last real batch for feature matching computation.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastRealBatch;

    /// <summary>
    /// Stores the last fake batch for feature matching computation.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastFakeBatch;

    // Some critics accept a different image size in each training phase. Remember which scoring
    // function those samples need, even if the model has moved on before diagnostics are requested.
    [Scratch]
    private Func<Tensor<T>, List<Tensor<T>>?, Tensor<T>>? _lastBatchCritic;

    /// <summary>
    /// Stores the last computed gradient penalty value for diagnostics.
    /// </summary>
    private T _lastGradientPenalty;

    /// <summary>
    /// Stores the last computed feature matching loss for diagnostics.
    /// </summary>
    private T _lastFeatureMatchingLoss;

    /// <summary>
    /// The discriminator loss of the last GAN iteration, for diagnostics. The compiled step keeps its loss on the
    /// device, and reading it every step made the host wait for the device to finish that step before it could prepare
    /// the next one; so the step's loss is held as an unread copy (<see cref="_discriminatorLossCopy"/>) and read when
    /// asked for. A copy, not the discriminator's current loss: a discriminator update made outside this network's
    /// <c>Train</c> must not be reported as this iteration's loss.
    /// </summary>
    private T _lastDiscriminatorLoss
    {
        get
        {
            if (_discriminatorLossCopy is { } copy)
            {
                _discriminatorLossCopy = null;
                _discriminatorLossValue = copy.Length > 0 ? copy[0] : NumOps.Zero;
                copy.Dispose();
            }
            return _discriminatorLossValue;
        }
        set
        {
            _discriminatorLossCopy?.Dispose();
            _discriminatorLossCopy = null;
            _discriminatorLossValue = value;
        }
    }

    private T _discriminatorLossValue;
    [Scratch]
    private Tensor<T>? _discriminatorLossCopy;

    /// <summary>
    /// The last generator loss, for diagnostics. A compiled generator step leaves it on the device
    /// (<see cref="_pendingGeneratorLoss"/>) until something asks for it.
    /// </summary>
    private T _lastGeneratorLoss
    {
        get
        {
            if (_pendingGeneratorLoss is { } pending)
            {
                _generatorLossValue = pending.Length > 0 ? pending[0] : NumOps.Zero;
                _pendingGeneratorLoss = null;
            }
            return _generatorLossValue;
        }
        set
        {
            _generatorLossValue = value;
            _pendingGeneratorLoss = null;
        }
    }

    private T _generatorLossValue;

    // The compiled generator step's loss tensor: the plan reuses it every step, so it always holds the latest loss.
    [Scratch]
    private Tensor<T>? _pendingGeneratorLoss;

    /// <summary>
    /// The last 100 generator losses. A step's loss is a device tensor the plan overwrites on the next step, so each
    /// one is copied on the device into a one-element snapshot and read on the host only when the history is.
    /// </summary>
    private sealed class GeneratorLossHistory
    {
        private const int Capacity = 100;
        private readonly List<Tensor<T>?> _snapshots = new();
        private readonly List<T> _values = new();
        private readonly Stack<Tensor<T>> _free = new();

        public int Count => _values.Count;

        public void Add(T value) => Push(null, value);

        public void AddDeferred(IEngine engine, Tensor<T> loss)
        {
            var snapshot = _free.Count > 0 ? _free.Pop() : new Tensor<T>(new[] { 1 });
            engine.TensorCopy(loss.Reshape(new[] { 1 }), snapshot);
            Push(snapshot, MathHelper.GetNumericOperations<T>().Zero);
        }

        private void Push(Tensor<T>? snapshot, T value)
        {
            _snapshots.Add(snapshot);
            _values.Add(value);
            if (_values.Count > Capacity)
            {
                if (_snapshots[0] is { } evicted) _free.Push(evicted);
                _snapshots.RemoveAt(0);
                _values.RemoveAt(0);
            }
        }

        public T this[int index]
        {
            get
            {
                if (_snapshots[index] is { } snapshot)
                {
                    _values[index] = snapshot[0];
                    _snapshots[index] = null;
                    _free.Push(snapshot);
                }
                return _values[index];
            }
        }

        public IEnumerable<T> Skip(int count)
        {
            for (int i = Math.Max(0, count); i < Count; i++) yield return this[i];
        }
    }

    /// <summary>
    /// Gets or sets whether training applies the enabled auxiliary losses.
    /// </summary>
    /// <value>The default is <c>true</c>. Enable gradient penalty and feature matching separately
    /// with <see cref="EnableGradientPenalty(bool)"/> and <see cref="UseFeatureMatching"/>.</value>
    public bool UseAuxiliaryLoss { get; set; } = true;

    /// <summary>
    /// Gets or sets the shared multiplier for gradient penalty and feature matching during training.
    /// </summary>
    /// <value>The default is 1.</value>
    /// <remarks>
    /// <para>The discriminator multiplies this value by the coefficient configured with
    /// <see cref="EnableGradientPenalty(bool, double)"/> (default 10). The generator multiplies it
    /// by <see cref="FeatureMatchingWeight"/> (default 1).</para>
    /// <para><b>For Beginners</b> With both losses enabled and their individual weights unchanged,
    /// setting this multiplier to 0.5 gives a gradient penalty weight of 5 and a feature matching
    /// weight of 0.5.</para>
    /// </remarks>
    public T AuxiliaryLossWeight { get; set; }

    /// <summary>
    /// Creates the combined GAN architecture from generator and discriminator architectures.
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateGANArchitecture(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType)
    {
        // For 3D input (images), use the discriminator's dimensions since it takes the image input
        // The GAN's combined architecture represents the data flow from image to output
        if (inputType == InputType.ThreeDimensional)
        {
            // Don't pass inputSize - let the validation calculate it from dimensions
            return new NeuralNetworkArchitecture<T>(
                inputType: inputType,
                taskType: NeuralNetworkTaskType.Generative,
                complexity: NetworkComplexity.Medium,
                inputSize: 0, // Let validation calculate from dimensions
                inputHeight: discriminatorArchitecture.InputHeight,
                inputWidth: discriminatorArchitecture.InputWidth,
                inputDepth: discriminatorArchitecture.InputDepth,
                outputSize: discriminatorArchitecture.OutputSize,
                layers: null);
        }

        // For 1D input, use the generator's input size
        return new NeuralNetworkArchitecture<T>(
            inputType: inputType,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Medium,
            inputSize: generatorArchitecture.InputSize,
            inputHeight: 0,
            inputWidth: 0,
            inputDepth: 1,
            outputSize: discriminatorArchitecture.OutputSize,
            layers: null);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="GenerativeAdversarialNetwork{T}"/> class.
    /// </summary>
    /// <param name="generatorArchitecture">The neural network architecture for the generator.</param>
    /// <param name="discriminatorArchitecture">The neural network architecture for the discriminator.</param>
    /// <param name="inputType">The type of input the GAN will process.</param>
    /// <param name="generatorOptimizer">The optimizer for the generator. If null, Adam optimizer is used.</param>
    /// <param name="discriminatorOptimizer">The optimizer for the discriminator. If null, Adam optimizer is used.</param>
    /// <param name="lossFunction">The loss function used to compute loss values during training.</param>
    /// <remarks>
    /// <para>
    /// This constructor initializes a new Generative Adversarial Network with the specified generator and discriminator
    /// architectures. It also sets up the optimization parameters and initializes tracking collections for monitoring
    /// training progress. The GAN's architecture is a combination of the generator and discriminator architectures.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up the complete GAN system with both networks.
    ///
    /// When creating a new GAN:
    /// - You provide separate architectures for the generator and discriminator
    /// - You can optionally provide custom optimizers for each network
    /// - The inputType specifies what kind of data the GAN will work with
    /// - If you don't specify optimizers, Adam optimizer is used by default
    ///
    /// Think of it like establishing the rules and roles for the forger and detective
    /// before their competition begins.
    /// </para>
    /// </remarks>
    public GenerativeAdversarialNetwork(NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null,
        ILossFunction<T>? lossFunction = null,
        GenerativeAdversarialNetworkOptions? options = null)
        : this(generatorArchitecture, discriminatorArchitecture, inputType, generatorOptimizer,
            discriminatorOptimizer, lossFunction, options,
            defaultGeneratorOptimizerOptions: null,
            defaultDiscriminatorOptimizerOptions: null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="GenerativeAdversarialNetwork{T}"/> class,
    /// optionally overriding the default Adam optimizer settings used by derived GAN types.
    /// </summary>
    protected GenerativeAdversarialNetwork(NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer,
        ILossFunction<T>? lossFunction,
        GenerativeAdversarialNetworkOptions? options,
        AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>? defaultGeneratorOptimizerOptions,
        AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>? defaultDiscriminatorOptimizerOptions)
        : base(CreateGANArchitecture(generatorArchitecture, discriminatorArchitecture, inputType),
            lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(generatorArchitecture.TaskType),
            (options ??= new GenerativeAdversarialNetworkOptions()).MaxGradNorm)
    {
        _options = options;
        _options.Validate();
        _discriminatorSteps = _options.DiscriminatorSteps;
        Options = _options;
        // Initialize auxiliary loss fields
        AuxiliaryLossWeight = NumOps.One;
        _lastGradientPenalty = NumOps.Zero;
        _lastFeatureMatchingLoss = NumOps.Zero;
        _discriminatorLossValue = NumOps.Zero;
        _generatorLossValue = NumOps.Zero;

        // Initialize tracking collections
        _generatorLosses = new GeneratorLossHistory();
        // Use each architecture's own InputType for its wrapper. Sharing one
        // `inputType` across both (e.g., ThreeDimensional for DCGAN) wraps
        // the 1D-latent generator in a CNN whose pre-Forward shape walk
        // (ResolveLazyLayerShapes) infers wrong dims for the first
        // Deconv — the saved layer's 512 input channels gets resolved to
        // 288, and SetParameters then rejects the 2097408-param block.
        // Honoring each architecture's declared InputType picks the right
        // wrapper (FeedForwardNeuralNetwork for 1D, CNN for 3D).
        // The Discriminator's task-specific loss function comes from the
        // GAN's `lossFunction` argument when present. This is what makes
        // BCEWithLogitsLoss-based stable adversarial training (Radford et
        // al. 2015 DCGAN, Goodfellow 2014 §3) actually wire through to the
        // Discriminator's TrainWithTape — without it the Discriminator
        // falls back to `GetDefaultLossFunction(BinaryClassification)` =
        // sigmoid-followed-by-BCE, whose `TensorClamp(predicted, 1e-7,
        // 1-1e-7)` kills gradients the instant the disc's deep
        // Conv+BN+LeakyReLU stack saturates the final sigmoid at init —
        // observed as "Parameters did not change after training" / "No
        // parameters changed after training — gradients may all be zero"
        // on the GAN.Training_ShouldChangeParameters invariants even
        // though every other piece of plumbing in this file is wired
        // correctly. Pass the user-supplied loss to the Discriminator's
        // CNN ctor so its TrainWithTape sees the right criterion.
        Generator = CreateNetworkForInputType(generatorArchitecture, null, _options.MaxGradNorm,
            GanArchitectureSeed.Component(_options.Seed, "generator"));
        Discriminator = CreateNetworkForInputType(discriminatorArchitecture, lossFunction, _options.MaxGradNorm,
            GanArchitectureSeed.Component(_options.Seed, "discriminator"));

        // The generator is a subgraph of the adversarial generator update (TrainCustomTapeStep runs the frozen
        // discriminator on its tape), so it never trains standalone. The discriminator update IS a standalone
        // supervised step: its fake batch comes from a detached generator forward that records nothing (#1390), so
        // Discriminator.Train sees only concat(real, fake) and labels, which its fused compiled session handles. It
        // used to be opted out too, from when the generator tape stayed open across the discriminator step; that
        // kept every discriminator update on the eager tape, with host syncs for gradient accumulation and the batch
        // norm running statistics (the larger share of a DCGAN step on CUDA).
        Generator.DisableStandaloneFusedTraining();
        _lossFunction = lossFunction;

        // Initialize optimizers (default to GAN-standard Adam if not provided). Derived GANs can
        // pass separate paper-faithful settings for generator/discriminator without relying on
        // virtual dispatch from this base constructor.
        _generatorOptimizer = generatorOptimizer ?? CreateDefaultOptimizer(Generator, defaultGeneratorOptimizerOptions, _options.MaxGradNorm);
        _discriminatorOptimizer = discriminatorOptimizer ?? CreateDefaultOptimizer(Discriminator, defaultDiscriminatorOptimizerOptions, _options.MaxGradNorm);

        // The GAN's optimizers are the ones both updates step with: the discriminator's Train and the generator's
        // adversarial tape step both resolve each network's configured train optimizer. Without this they fell back
        // to each network's generic Adam (lr 1e-3, beta1 0.9), and a passed optimizer, or the GAN Adam default
        // (lr 2e-4, beta1 0.5), was never used. Only a caller's optimizer is installed as explicitly configured; the
        // library default is adopted as a lazily defaulted optimizer, so an out-of-memory retry may still rebuild it
        // as 8-bit, as for any defaulted optimizer.
        InstallTrainOptimizer(Generator, _generatorOptimizer, explicitlyConfigured: generatorOptimizer is not null);
        InstallTrainOptimizer(Discriminator, _discriminatorOptimizer, explicitlyConfigured: discriminatorOptimizer is not null);

        InitializeLayers();
    }

    private static void InstallTrainOptimizer(NeuralNetworkBase<T> network,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer, bool explicitlyConfigured)
    {
        if (explicitlyConfigured) network.SetBaseTrainOptimizer(optimizer);
        // The GAN's default (Adam 2e-4 / 0.5) replaces the network's own constructor default: a
        // ConvolutionalNeuralNetwork builds an AMSGrad Adam at 1e-3 / 0.9 for itself, and first-wins adoption kept that
        // one, so DCGAN never stepped with its documented optimizer (#3088). It stays a defaulted optimizer.
        else network.ReplaceDefaultedOptimizer(optimizer);
    }

    /// <summary>
    /// Creates Adam options for GAN-family defaults.
    /// </summary>
    protected static AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> CreateAdamOptimizerOptions(
        double initialLearningRate = DefaultGanAdamLearningRate,
        double beta1 = DefaultGanAdamBeta1,
        double beta2 = DefaultGanAdamBeta2,
        double learningRateDecay = 0.0)
        => new()
        {
            InitialLearningRate = initialLearningRate,
            Beta1 = beta1,
            Beta2 = beta2,
            LearningRateDecay = learningRateDecay,
        };

    /// <summary>
    /// Creates the default per-network optimizer used when the caller does not supply one.
    /// The fallback is the common stable GAN Adam setting lr=0.0002, beta1=0.5, beta2=0.999.
    /// </summary>
    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer(
        NeuralNetworkBase<T> network,
        AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>? options,
        double maxGradNorm)
    {
        var optimizerOptions = options is null
            ? CreateAdamOptimizerOptions()
            : new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>(options);
        optimizerOptions.EnableGradientClipping = maxGradNorm > 0.0;
        optimizerOptions.MaxGradientNorm = maxGradNorm;

        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(network, optimizerOptions);
    }

    /// <summary>The network for an architecture's input: convolutional for images, fully connected otherwise.</summary>
    private static NeuralNetworkBase<T> CreateNetworkForInputType(
        NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm, int? seed)
        => architecture.InputType == InputType.ThreeDimensional
            ? new ConvolutionalNeuralNetwork<T>(architecture, lossFunction: lossFunction ?? NeuralNetworkHelper<T>.GetRawScoreLoss(architecture),
                options: new ConvolutionalNeuralNetworkOptions { MaxGradNorm = maxGradNorm, Seed = seed })
            : new FeedForwardNeuralNetwork<T>(architecture, lossFunction: lossFunction,
                options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = maxGradNorm, Seed = seed });

    /// <summary>
    /// Performs one step of training for both the generator and discriminator using tensor batches.
    /// </summary>
    /// <param name="realImages">A tensor containing real images for training the discriminator.</param>
    /// <param name="noise">A tensor containing random noise for training the generator.</param>
    /// <returns>A tuple containing the discriminator and generator loss values.</returns>
    /// <remarks>
    /// <para>
    /// This method performs one complete training iteration for the GAN using tensor-based operations
    /// for maximum efficiency. It first trains the Discriminator on batches of both real images and 
    /// fake images generated by the Generator. Then it trains the Generator to create images that can
    /// fool the Discriminator. This adversarial training process is optimized for batch processing.
    /// </para>
    /// <para><b>For Beginners:</b> This is one round of the competition between generator and discriminator.
    /// 
    /// The tensor-based training step:
    /// - Processes entire batches of images in parallel
    /// - First trains the discriminator on both real and generated images
    /// - Then trains the generator to create more convincing fake images
    /// - Returns the loss values to track progress
    /// - Is much faster than training with individual vectors
    /// 
    /// This efficient implementation is critical for training GANs in reasonable timeframes.
    /// </para>
    /// </remarks>
    public (T discriminatorLoss, T generatorLoss) TrainStep(Tensor<T> realImages, Tensor<T> noise)
    {
        // One adversarial iteration, exactly the one Train runs: the discriminator on real and generated samples, then
        // the generator through the frozen discriminator. This used to train the generator with
        // Generator.Train(noise, realLabels), regressing its images onto the [batch, 1] "real" labels instead of
        // learning from the discriminator.
        Train(noise, realImages);
        return (_lastDiscriminatorLoss, _lastGeneratorLoss);
    }

    // The steps' losses read only what goes into the step; a compiled step still takes a target.
    private static readonly Tensor<T> StepTarget = new Tensor<T>(new[] { 1 });

    /// <summary>
    /// Evaluates the GAN by generating a batch of images and calculating metrics for their quality.
    /// </summary>
    /// <param name="sampleSize">The number of images to generate for evaluation.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// This tensor-based method evaluates the current performance of the GAN by generating a batch
    /// of images and calculating several metrics. It computes statistics on the discriminator scores,
    /// checks for diversity in the outputs, and detects potential mode collapse. This efficient
    /// implementation processes all images in parallel for better performance.
    /// </para>
    /// <para><b>For Beginners:</b> This tests how well the GAN is performing using batch processing.
    /// 
    /// The tensor-based evaluation:
    /// - Generates multiple sample images in a single batch operation
    /// - Has the discriminator score all images at once
    /// - Calculates statistics like average score and diversity measures
    /// - Identifies potential issues like mode collapse
    /// 
    /// This provides comprehensive metrics on GAN performance in an efficient manner.
    /// </para>
    /// </remarks>
    public Dictionary<string, double> EvaluateModel(int sampleSize = 100)
    {
        var metrics = new Dictionary<string, double>();

        // Generate sample images in a single batch
        var noise = GenerateRandomNoiseTensor(sampleSize, Generator.Architecture.InputSize);
        var generatedImages = GenerateImages(noise);

        // Get discriminator scores for all images at once
        var discriminatorScores = DiscriminateImages(generatedImages);

        // Convert to list for statistical calculations
        var scoresList = new List<double>(sampleSize);
        if (sampleSize > 0)
        {
            scoresList.AddRange(Engine.TensorSlice(discriminatorScores, [0, 0], [sampleSize, 1]).Cast<double>().ToVector().ToArray());
        }

        // Calculate metrics
        double averageScore = scoresList.Average();
        double stdDevScore = StatisticsHelper<double>.CalculateStandardDeviation(scoresList);
        double minScore = scoresList.Min();
        double maxScore = scoresList.Max();

        // Recent loss values
        double recentLoss = _generatorLosses.Count > 0 ?
            Convert.ToDouble(_generatorLosses[_generatorLosses.Count - 1]) : 0.0;

        // Store metrics
        metrics["AverageDiscriminatorScore"] = averageScore;
        metrics["MinDiscriminatorScore"] = minScore;
        metrics["MaxDiscriminatorScore"] = maxScore;
        metrics["ScoreStandardDeviation"] = stdDevScore;
        metrics["ScoreRange"] = maxScore - minScore;
        metrics["RecentGeneratorLoss"] = recentLoss;

        // Advanced metrics for diagnosing GAN issues

        // Mode collapse indicator (if very low standard deviation, might indicate mode collapse)
        bool potentialModeCollapse = stdDevScore < 0.05;
        metrics["PotentialModeCollapse"] = potentialModeCollapse ? 1.0 : 0.0;

        // Training stability indicator
        if (_generatorLosses.Count >= 20)
        {
            var recentLosses = _generatorLosses.Skip(_generatorLosses.Count - 20).Select(l => Convert.ToDouble(l)).ToList();
            double lossVariance = StatisticsHelper<double>.CalculateVariance(recentLosses);
            metrics["LossVariance"] = lossVariance;
            metrics["TrainingStability"] = lossVariance < 0.01 ? 1.0 : 0.0; // 1 means stable
        }

        return metrics;
    }

    /// <summary>
    /// Initializes the layers of the Generative Adversarial Network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method is overridden from the base class but is empty because a GAN doesn't use layers directly.
    /// Instead, the GAN architecture consists of two separate neural networks (Generator and Discriminator)
    /// that each have their own layers. These networks are initialized separately in the constructor.
    /// </para>
    /// <para><b>For Beginners:</b> This method is empty because GANs work differently from standard neural networks.
    /// 
    /// Unlike traditional neural networks:
    /// - GANs don't have a single sequence of layers
    /// - Instead, they consist of two separate networks (Generator and Discriminator)
    /// - Each of these networks has its own layers
    /// - These networks are initialized separately in the constructor
    /// 
    /// This method is only included because it's required by the base class,
    /// but it doesn't need to do anything in a GAN implementation.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        // GAN doesn't use layers directly, so this method is empty
    }

    /// <summary>
    /// Propagates training/eval mode to the Generator and Discriminator
    /// sub-networks. The base implementation walks <see cref="Layers"/>,
    /// which is empty for a GAN — Generator and Discriminator each carry
    /// their own layer stack. Without this override <c>SetTrainingMode(false)</c>
    /// would be a no-op against the sub-networks' BN / Dropout layers,
    /// and a post-train <c>Predict</c> would still run BN in training mode
    /// (computing batch stats from the single probe sample) instead of
    /// using the running statistics — matching PyTorch's
    /// <c>model.eval()</c> contract, which walks the module tree.
    /// </summary>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        Generator.SetTrainingMode(isTraining);
        Discriminator.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Resolves each sub-network's lazy layers through ITS OWN architecture instead of running the
    /// base sequential walk from this model's <see cref="NeuralNetworkBase{T}.Architecture"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A GAN is not a plain sequential chain — it is two chains fed by different things. The
    /// GAN-level architecture mirrors the IMAGE side (rank-3 for DCGAN, because that is what the
    /// discriminator consumes), while the generator is fed a rank-1 latent vector. The base walk
    /// starts from this model's architecture input and propagates it through every layer it can
    /// reach, so it drove an image shape into the GENERATOR: the first transposed convolution took
    /// its input depth from the image's channel count and allocated its kernel at that width.
    /// </para>
    /// <para>
    /// That is unrecoverable rather than merely wrong, because the resolution also trips the
    /// first-forward latch — so the real latent forward never re-resolves, and the layer throws
    /// "Input inChannels (512) must match kernel inChannels (3)" on DCGAN (and 8 vs 1 on
    /// ProgressiveGAN, the same numbers one channel count apart). Both models failed before a
    /// single gradient was computed, in SetTrainingMode, which is why Predict and Train reported
    /// identical errors.
    /// </para>
    /// <para>
    /// Delegating is also what the base method's own remarks prescribe: it is virtual precisely so
    /// a model whose topology is not a plain chain resolves through its real topology. Each
    /// sub-network is itself idempotent, so repeating this walk is safe.
    /// </para>
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        Generator.ResolveLazyLayerShapesFromOwnArchitecture();
        Discriminator.ResolveLazyLayerShapesFromOwnArchitecture();
    }

    /// <summary>
    /// Performs a forward pass through the generator network using a tensor input.
    /// </summary>
    /// <param name="input">The input tensor containing noise vectors to generate images from.</param>
    /// <returns>A tensor containing the generated images.</returns>
    /// <remarks>
    /// <para>
    /// This method is part of the INeuralNetwork interface implementation. In the context of a GAN,
    /// "prediction" means using the generator to create synthetic data from random noise input.
    /// The method supports batch processing by handling tensor inputs that may contain multiple
    /// noise vectors.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates synthetic images from random noise.
    /// 
    /// When you call Predict:
    /// - The input tensor contains one or more random noise patterns
    /// - These noise patterns are passed through the generator network
    /// - The generator transforms the noise into synthetic images
    /// - The output tensor contains the resulting synthetic images
    /// 
    /// This is the same underlying process as GenerateImage(), but works with tensors
    /// instead of vectors, allowing for batch processing of multiple inputs at once.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // For a GAN, prediction means generating data using the generator.
        // Use the GENERATOR's input type (not the GAN-level Architecture.InputType)
        // because the latter mirrors the image-side data type (3D for DCGAN)
        // while the generator's input is the latent vector (1D). Reading the
        // wrong source classifies a rank-1 latent as a single-sample 3D image
        // and routes it to the "input doesn't match" else-branch.
        var expectedInputRank = Generator.Architecture.InputType switch
        {
            InputType.OneDimensional => 1,
            InputType.TwoDimensional => 2,
            InputType.ThreeDimensional => 3,
            _ => 1
        };

        // If input rank matches expected, it's a single sample.
        // Promote single samples to batched form so the generator sees a
        // consistent rank-N+1 [batch, …] input — Dense/Reshape layers
        // assume the leading axis is batch, and a rank-1 latent gets
        // misinterpreted as "batch=latentDim" through ReshapeLayer.
        if (input.Rank == expectedInputRank)
        {
            // Reshape to add a leading batch dim of 1.
            var batched = new int[input.Rank + 1];
            batched[0] = 1;
            for (int i = 0; i < input.Rank; i++) batched[i + 1] = input.Shape[i];
            return Generator.Predict(input.Reshape(batched));
        }
        else if (input.Rank == expectedInputRank + 1)
        {
            // Batched input — the generator already understands [batch, …]
            // layouts (Dense / Reshape / ConvTranspose all treat the leading
            // axis as batch). Routing through GetSlice + Generator.Predict
            // re-strips the batch axis and re-triggers the same shape bug
            // the single-sample branch above had to reshape around.
            return Generator.Predict(input);
        }
        else
        {
            // Input rank doesn't match expected - try to use it directly
            // This supports flexible input types
            return Generator.Predict(input);
        }
    }

    /// <summary>
    /// Takes one discriminator step on real images and on images generated from <paramref name="noise"/>.
    /// </summary>
    /// <remarks>
    /// The discriminator reads the two halves in separate passes, so batch normalization never mixes real and generated
    /// statistics, and its loss is the sum of both halves (Goodfellow et al. 2014, algorithm 1; the DCGAN authors' code).
    /// The generated images come from a training-mode pass that records nothing. Its memory, and the batch built from it,
    /// is freed as soon as the step returns.
    /// </remarks>
    private void TrainDiscriminator(Tensor<T> realImages, Tensor<T> noise)
    {
        int batchSize = realImages.Shape[0];
        using var scope = AiDotNet.Tensors.Engines.TensorScope.Begin();
        Generator.ForwardForTrainingDetached(noise, generated =>
        {
            if (generated.Length != realImages.Length)
                throw new ArgumentException(
                    $"The generator makes images of shape [{string.Join(", ", generated._shape)}], the real ones are "
                    + $"[{string.Join(", ", realImages._shape)}].", nameof(realImages));
            var fakeImages = generated.Rank == realImages.Rank ? generated : Engine.Reshape(generated, realImages._shape);
            var both = Engine.TensorConcatenate(new[] { realImages, fakeImages }, axis: 0);
            // What the step keeps (its loss, its compiled plan's buffers) is its own: the scope must not free it, and the
            // generator pass must not take its memory back.
            using (AiDotNet.Tensors.Engines.TensorScope.Suspend())
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            {
                RememberBatch(realImages, fakeImages);

                var deferred = Discriminator.TrainCustomTapeStepDeferred(
                    both,
                    StepTarget,
                    images => DiscriminatorLoss(
                        Engine.TensorNarrow(images, 0, 0, batchSize), Engine.TensorNarrow(images, 0, batchSize, batchSize)),
                    static (loss, _) => loss,
                    out T loss, GradientPenaltyEagerReason);
                _lastDiscriminatorLoss = loss;
                // The compiled step reuses its loss tensor, so an unread loss is kept as a copy.
                if (deferred is not null)
                {
                    using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                    _discriminatorLossCopy = Engine.TensorAddScalar(deferred, NumOps.Zero);
                }
            }
        });
    }

    /// <summary>Keeps the images the auxiliary losses are reported for.</summary>
    internal void RememberBatch(Tensor<T> realImages, Tensor<T> fakeImages,
        Func<Tensor<T>, List<Tensor<T>>?, Tensor<T>>? critic = null)
    {
        if (!HasAuxiliaryTerm) return;
        _lastRealBatch = realImages.Clone();
        _lastFakeBatch = fakeImages.Clone();
        _lastBatchCritic = critic;
    }

    /// <summary>Records the losses of a derived model's own training step.</summary>
    internal void RecordLosses(T discriminatorLoss, T generatorLoss)
    {
        _discriminatorLossCopy = null;
        _pendingGeneratorLoss = null;
        _lastDiscriminatorLoss = discriminatorLoss;
        _lastGeneratorLoss = generatorLoss;
        _generatorLosses.Add(generatorLoss);
        LastLoss = generatorLoss;
    }

    internal bool HasAuxiliaryTerm => UseAuxiliaryLoss && (_useGradientPenalty || UseFeatureMatching);

    internal string? GradientPenaltyEagerReason => UseAuxiliaryLoss && _useGradientPenalty
        ? "Gradient penalty differentiates a nested tape (createGraph: true)." : null;

    // A compiled step freezes the settings that choose what its objective computes, so each combination has its own plan
    // (see ObjectiveTarget). Weights are part of the data instead. The generator's step also reads feature matching.
    // The penalized critic needs a live tape for its inner derivative, even in models that
    // assemble their own objectives. Its optimizer keeps the moments of earlier compiled steps.
    internal T TrainAdversarialStep(NeuralNetworkBase<T> network, Tensor<T> data,
        Func<Tensor<T>, Tensor<T>> objective, string settings = "")
    {
        bool isDiscriminator = ReferenceEquals(network, Discriminator);
        return isDiscriminator && GradientPenaltyEagerReason is { } reason
            ? network.TrainObjectiveFused(data, objective, eagerReason: reason)
            : network.TrainCustomTapeStep(data,
                network.ObjectiveTarget(isDiscriminator ? settings : settings + "/" + FeatureMatchingSettings),
                objective, static (value, _) => value);
    }

    private Tensor<T> DiscriminatorLoss(Tensor<T> realImages, Tensor<T> fakeImages)
    {
        var loss = Engine.TensorAdd(
            AdversarialLoss(Discriminator.ForwardForTraining(realImages), targetIsReal: true),
            AdversarialLoss(Discriminator.ForwardForTraining(fakeImages), targetIsReal: false));
        return WithGradientPenalty(loss, realImages, fakeImages, Discriminator.ForwardForTraining);
    }

    /// <summary>A discriminator loss with the gradient penalty added when it is switched on.</summary>
    internal Tensor<T> WithGradientPenalty(Tensor<T> loss, Tensor<T> realImages, Tensor<T> fakeImages, Func<Tensor<T>, Tensor<T>> critic)
    {
        if (!UseAuxiliaryLoss || !_useGradientPenalty) return loss;
        var penalty = WassersteinCriticStep<T>.GradientPenalty(Engine, realImages, fakeImages, critic, Random);
        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(penalty,
            NumOps.Multiply(AuxiliaryLossWeight, NumOps.FromDouble(_gradientPenaltyLambda))));
    }

    /// <summary>
    /// The loss of the discriminator's scores against "all real" or "all generated": the model's own loss function when it
    /// was given one, binary cross-entropy otherwise.
    /// </summary>
    internal Tensor<T> AdversarialLoss(Tensor<T> scores, bool targetIsReal)
    {
        // Binary cross-entropy has a form of its own that reads logits and probabilities alike.
        if (_lossFunction is null or BinaryCrossEntropyLoss<T> or BinaryCrossEntropyWithLogitsLoss<T>)
            return Discriminator.BinaryCrossEntropyOnTape(scores, targetIsReal);
        var target = new Tensor<T>(scores._shape);
        if (targetIsReal) Engine.TensorFill(target, NumOps.One);
        else if (_lossFunction is HingeLoss<T> or SquaredHingeLoss<T> or WassersteinLoss<T>)
            Engine.TensorFill(target, NumOps.Negate(NumOps.One));
        return _lossFunction.ComputeTapeLoss(scores, target);
    }

    /// <summary>
    /// Takes one generator step: its images should pass for real with the discriminator, whose weights stay fixed but which
    /// runs in training mode as in its own step.
    /// </summary>
    private void TrainGenerator(Tensor<T> realImages, Tensor<T> noise)
    {
        bool matchFeatures = MatchesFeatures;
        int[] noiseShape = noise._shape, realShape = realImages._shape;
        var deferred = Generator.TrainCustomTapeStepDeferred(
            matchFeatures ? StepInputPacking<T>.Pack(noise, realImages, FeatureMatchingScale()) : noise,
            Generator.ObjectiveTarget(FeatureMatchingSettings),
            data => matchFeatures
                ? GeneratorLoss(StepInputPacking<T>.Slice(data, 0, noiseShape), realShape, StepInputPacking<T>.Slice(data, noise.Length, realShape),
                    StepInputPacking<T>.Slice(data, noise.Length + realImages.Length, [1]))
                : GeneratorLoss(data, realShape, null, null),
            static (loss, _) => loss,
            out T loss);
        _lastGeneratorLoss = loss;
        _pendingGeneratorLoss = deferred;
        if (deferred is null || deferred.Length != 1)
        {
            _generatorLosses.Add(_lastGeneratorLoss);
            LastLoss = _lastGeneratorLoss;
        }
        else
        {
            _generatorLosses.AddDeferred(Engine, deferred);
            SetLastLossDeferred(deferred);
        }
    }

    // The non-saturating loss -mean log D(G(z)) (Goodfellow et al. 2014, section 3), with the distance between the mean
    // features of real and generated images when that is switched on (Salimans et al. 2016, section 3.1).
    private Tensor<T> GeneratorLoss(Tensor<T> noise, int[] realShape, Tensor<T>? realImages, Tensor<T>? matchingScale)
    {
        var generated = Generator.ForwardForTraining(noise);
        if (generated.Rank != realShape.Length) generated = Engine.Reshape(generated, realShape);
        if (realImages is null || matchingScale is null) return AdversarialLoss(Discriminator.ForwardForTraining(generated), targetIsReal: true);

        var layers = FeatureLayers();
        var (scores, fakeFeatures) = DiscriminatorFeatures(generated, layers);
        return WithFeatureMatching(AdversarialLoss(scores, targetIsReal: true), realImages, fakeFeatures, matchingScale);
    }

    /// <summary>A generator loss with the distance between real and generated features added when it is switched on.</summary>
    /// <param name="scale">The part of the step's data that <see cref="FeatureMatchingScale"/> gave.</param>
    internal Tensor<T> WithFeatureMatching(Tensor<T> loss, Tensor<T> realImages, List<Tensor<T>> fakeFeatures, Tensor<T> scale)
    {
        if (!MatchesFeatures) return loss;
        // The real-image pass only supplies a reference. It must not advance the discriminator's
        // running statistics a second time or change the features used in the next iteration.
        using var hold = CompiledStepRandom<T>.HoldStepState();
        var (_, realFeatures) = DiscriminatorFeatures(realImages, FeatureLayers());
        return Engine.TensorAdd(loss, TrainingObjective<T>.Scale(FeatureDistance(realFeatures, fakeFeatures), scale));
    }

    internal bool MatchesFeatures => UseAuxiliaryLoss && UseFeatureMatching;

    /// <summary>The weight of feature matching as a part of the generator step's data.</summary>
    internal Tensor<T> FeatureMatchingScale()
        => TrainingObjective<T>.Weight(NumOps.Multiply(AuxiliaryLossWeight, NumOps.FromDouble(FeatureMatchingWeight)));

    /// <summary>
    /// The layers the generator's loss matches, read at every step so that in-place edits count; empty when feature
    /// matching is off. They are constants of a compiled step, so each selection has a plan of its own.
    /// </summary>
    internal string FeatureMatchingSettings => MatchesFeatures ? "features " + string.Join(",", FeatureLayers()) : string.Empty;

    /// <summary>The number of feature maps <see cref="FeatureMatchingLayers"/> can choose from.</summary>
    internal virtual int FeatureLayerCount => Discriminator.Layers.Count;

    internal virtual (Tensor<T> Scores, List<Tensor<T>> Features) DiscriminatorFeatures(Tensor<T> images, int[] layers)
    {
        var features = new List<Tensor<T>>();
        var current = images;
        for (int i = 0; i < Discriminator.Layers.Count; i++)
        {
            current = Discriminator.Layers[i].Forward(current);
            if (Array.IndexOf(layers, i) >= 0) features.Add(current);
        }

        return (current, features);
    }

    // The mean over the layers of the mean squared distance between the batches' mean features.
    private Tensor<T> FeatureDistance(List<Tensor<T>> real, List<Tensor<T>> fake)
    {
        var distances = real.Zip(fake, (realLayer, fakeLayer) =>
        {
            var difference = Engine.TensorSubtract(
                Engine.ReduceMean(realLayer, new[] { 0 }, keepDims: false), Engine.ReduceMean(fakeLayer, new[] { 0 }, keepDims: false));
            return Engine.ReduceMean(Engine.TensorMultiply(difference, difference),
                Enumerable.Range(0, difference.Rank).ToArray(), keepDims: false);
        }).ToList();
        return Engine.TensorMultiplyScalar(distances.Aggregate((sum, next) => Engine.TensorAdd(sum, next)), NumOps.FromDouble(1.0 / distances.Count));
    }

    internal int[] FeatureLayers() => FeatureLayers(FeatureLayerCount);

    private int[] FeatureLayers(int count)
    {
        if (FeatureMatchingLayers is not { Length: > 0 } chosen)
            return new[] { count / 4, count / 2, count * 3 / 4 }.Distinct().ToArray();
        var layers = chosen.Select(layer => layer < 0 ? count + layer : layer).Distinct().ToArray();
        if (layers.Any(layer => layer < 0 || layer >= count))
            throw new InvalidOperationException(
                $"FeatureMatchingLayers names a layer the discriminator does not have; it has {count}.");
        return layers;
    }

    /// <summary>
    /// Runs one adversarial iteration (Goodfellow et al. 2014, algorithm 1): the discriminator steps, then one generator step.
    /// </summary>
    /// <param name="input">The noise the generator starts from.</param>
    /// <param name="expectedOutput">As many real images.</param>
    /// <returns>Always true: the iteration is this model's training step.</returns>
    /// <exception cref="ArgumentException">Thrown when the two batches differ in size.</exception>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A sample without a batch axis becomes a batch of one.
        var noise = WithBatchAxis(input, Generator.Architecture.InputType);
        var realImages = WithBatchAxis(expectedOutput, Discriminator.Architecture.InputType);
        if (noise.Shape[0] != realImages.Shape[0])
            throw new ArgumentException(
                $"GAN.Train: input batch size {noise.Shape[0]} does not match expected output batch size "
                + $"{realImages.Shape[0]}. Latent and real batches must be aligned.");

        Generator.SetTrainingMode(true);
        Discriminator.SetTrainingMode(true);
        for (int step = 0; step < _discriminatorSteps; step++)
        {
            // Every further discriminator step of the iteration judges images from noise of its own.
            TrainDiscriminator(realImages, step == 0
                ? noise
                : Engine.Reshape(GenerateRandomNoiseTensor(noise.Shape[0], noise.Length / noise.Shape[0]), noise._shape));
        }

        TrainGenerator(realImages, noise);
        return true;
    }

    /// <summary>
    /// Generates synthetic images using tensor operations.
    /// </summary>
    /// <param name="noise">The tensor containing the noise input.</param>
    /// <returns>A tensor containing generated images.</returns>
    /// <remarks>
    /// <para>
    /// This method generates synthetic images by passing noise through the generator network
    /// using tensor operations. It supports both single inputs and batches.
    /// </para>
    /// <para><b>For Beginners:</b> This creates fake images from random noise patterns.
    /// 
    /// The process:
    /// - Takes random noise as input (the creative inspiration)
    /// - Passes it through the generator network
    /// - Produces synthetic images as output
    /// - Works efficiently with batches of inputs
    /// </para>
    /// </remarks>
    public Tensor<T> GenerateImages(Tensor<T> noise)
    {
        Generator.SetTrainingMode(false);
        return GenerateImagesCore(noise);
    }

    // Derived conditional generators can also accept a row that already carries the condition.
    internal virtual Tensor<T> GenerateImagesCore(Tensor<T> noise) => Predict(noise);

    /// <summary>
    /// Evaluates how real a batch of images appears to the discriminator.
    /// </summary>
    /// <param name="images">The tensor containing images to evaluate.</param>
    /// <returns>A tensor containing discriminator scores for each image.</returns>
    /// <remarks>
    /// <para>
    /// This method evaluates how realistic a batch of images appears to the discriminator,
    /// returning a score between 0 and 1 for each image where higher values indicate
    /// more realistic images.
    /// </para>
    /// <para><b>For Beginners:</b> This checks how convincing the generated images are.
    /// 
    /// The discriminator's evaluation:
    /// - Examines each image in the batch
    /// - Scores each image between 0 and 1
    /// - Higher scores mean more convincing/realistic images
    /// - Provides feedback on the generator's performance
    /// </para>
    /// </remarks>
    public Tensor<T> DiscriminateImages(Tensor<T> images)
    {
        // Set discriminator to inference mode
        Discriminator.SetTrainingMode(false);

        // Discriminate images using tensor operations
        return Discriminator.Predict(images);
    }

    /// <summary>
    /// Generates a tensor of random noise for the generator.
    /// </summary>
    /// <param name="batchSize">The number of noise vectors to generate.</param>
    /// <param name="noiseSize">The size of each noise vector.</param>
    /// <returns>A tensor containing random noise from a normal distribution.</returns>
    /// <remarks>
    /// <para>
    /// This method efficiently generates a batch of noise vectors using a normal distribution,
    /// which serves as input to the generator for creating synthetic images.
    /// </para>
    /// <para><b>For Beginners:</b> This creates random starting points for image generation.
    /// 
    /// The noise generation:
    /// - Creates multiple random inputs in a single operation
    /// - Uses a normal distribution (bell curve) for better results
    /// - Each noise pattern will result in a different image
    /// - Efficient batch processing for better performance
    /// </para>
    /// </remarks>
    public virtual Tensor<T> GenerateRandomNoiseTensor(int batchSize, int noiseSize)
    {
        if (batchSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");
        }

        if (noiseSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(noiseSize), noiseSize, "Noise size must be positive.");
        }

        int totalElements = batchSize * noiseSize;

        // === Vectorized Box-Muller transform using new IEngine methods (Phase C) ===
        // Generate uniform random numbers using TensorRandomUniformRange
        int halfElements = (totalElements + 1) / 2;

        // u2 is in [0, 1)
        var u2 = Engine.TensorRandomUniformRange<T>([halfElements], NumOps.Zero, NumOps.One, Random.Next());

        // u1 is 1 - random to get (0, 1] and avoid log(0)
        var u1Temp = Engine.TensorRandomUniformRange<T>([halfElements], NumOps.Zero, NumOps.One, Random.Next());
        var u1 = Engine.ScalarMinusTensor(NumOps.One, u1Temp);

        // Vectorized Box-Muller: radius = sqrt(-2 * log(u1)), theta = 2 * pi * u2
        var logU1 = Engine.TensorLog(u1);
        var negTwoLogU1 = Engine.TensorMultiplyScalar(logU1, NumOps.FromDouble(-2.0));
        var radius = Engine.TensorSqrt(negTwoLogU1);

        var theta = Engine.TensorMultiplyScalar(u2, NumOps.FromDouble(2.0 * Math.PI));

        // z1 = radius * cos(theta), z2 = radius * sin(theta)
        var cosTheta = Engine.TensorCos(theta);
        var sinTheta = Engine.TensorSin(theta);

        var z1 = Engine.TensorMultiply(radius, cosTheta);
        var z2 = Engine.TensorMultiply(radius, sinTheta);

        // Interleave z1 and z2 into the final noise tensor
        var noiseData = new T[totalElements];
        var z1Array = z1.ToArray();
        var z2Array = z2.ToArray();

        for (int i = 0; i < halfElements; i++)
        {
            int idx = i * 2;
            if (idx < totalElements)
                noiseData[idx] = z1Array[i];
            if (idx + 1 < totalElements)
                noiseData[idx + 1] = z2Array[i];
        }

        return new Tensor<T>(noiseData, [batchSize, noiseSize]);
    }

    /// <summary>
    /// Evaluates the GAN using tensor operations.
    /// </summary>
    /// <param name="sampleSize">The number of images to generate for evaluation.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method evaluates GAN performance by generating images and calculating metrics
    /// using tensor operations throughout. This provides a more efficient evaluation
    /// compared to the previous vector-based approach.
    /// </para>
    /// <para><b>For Beginners:</b> This tests how well the GAN is performing.
    /// 
    /// The tensor-based evaluation:
    /// - Generates multiple images in a single batch operation
    /// - Has the discriminator evaluate all images at once
    /// - Calculates statistics on the quality and diversity of the outputs
    /// - Provides metrics to track training progress
    /// </para>
    /// </remarks>
    public Dictionary<string, double> EvaluateModelWithTensors(int sampleSize = 100)
    {
        var metrics = new Dictionary<string, double>();

        // Generate sample images using tensor operations
        var noise = GenerateRandomNoiseTensor(sampleSize, Generator.Architecture.InputSize);
        var generatedImages = GenerateImages(noise);

        // Get discriminator scores for all images at once
        var discriminatorScores = DiscriminateImages(generatedImages);

        // Extract scores for calculations
        var scoresList = new List<double>(sampleSize);
        if (sampleSize > 0)
        {
            scoresList.AddRange(Engine.TensorSlice(discriminatorScores, [0, 0], [sampleSize, 1]).Cast<double>().ToVector().ToArray());
        }

        // Calculate metrics
        double averageScore = scoresList.Average();
        double stdDevScore = StatisticsHelper<double>.CalculateStandardDeviation(scoresList);
        double minScore = scoresList.Min();
        double maxScore = scoresList.Max();

        // Recent loss values
        double recentLoss = _generatorLosses.Count > 0 ?
            Convert.ToDouble(_generatorLosses[_generatorLosses.Count - 1]) : 0.0;

        // Store metrics
        metrics["AverageDiscriminatorScore"] = averageScore;
        metrics["MinDiscriminatorScore"] = minScore;
        metrics["MaxDiscriminatorScore"] = maxScore;
        metrics["ScoreStandardDeviation"] = stdDevScore;
        metrics["ScoreRange"] = maxScore - minScore;
        metrics["RecentGeneratorLoss"] = recentLoss;

        // Mode collapse indicator (if very low standard deviation, might indicate mode collapse)
        metrics["PotentialModeCollapse"] = stdDevScore < 0.05 ? 1.0 : 0.0;

        return metrics;
    }

    /// <summary>
    /// Generates high-quality images by filtering based on discriminator scores.
    /// </summary>
    /// <param name="count">The number of images to generate.</param>
    /// <param name="minDiscriminatorScore">The minimum score threshold for quality images.</param>
    /// <returns>A tensor of images that meet the quality threshold.</returns>
    /// <remarks>
    /// <para>
    /// This method generates multiple images and filters them based on discriminator scores.
    /// Only images that exceed the specified quality threshold are returned, ensuring
    /// better overall output quality.
    /// </para>
    /// <para><b>For Beginners:</b> This creates multiple high-quality fake images.
    /// 
    /// The process:
    /// - Generates more images than requested
    /// - Uses the discriminator to evaluate their quality
    /// - Keeps only the most convincing/realistic ones
    /// - Returns images that meet your quality standards
    /// 
    /// This is useful for applications where you want only the best outputs.
    /// </para>
    /// </remarks>
    public Tensor<T> GenerateQualityImages(int count, double minDiscriminatorScore = 0.7)
    {
        // Generate more images than needed to account for filtering
        int oversampling = (int)(count * 1.5);

        // Generate candidate images
        var noise = GenerateRandomNoiseTensor(oversampling, Generator.Architecture.InputSize);
        var candidateImages = GenerateImages(noise);

        // Score all images with the discriminator
        var scores = DiscriminateImages(candidateImages);

        // Select images meeting the quality threshold
        var threshold = NumOps.FromDouble(minDiscriminatorScore);
        var qualityImages = new List<Tensor<T>>();

        // score >= threshold per candidate (NaN is not)
        var passes = oversampling > 0
            ? Engine.TensorMax(
                Engine.TensorGreaterThan(Engine.TensorSlice(scores, [0, 0], [oversampling, 1]), threshold),
                Engine.TensorEquals(Engine.TensorSlice(scores, [0, 0], [oversampling, 1]), threshold)).Cast<int>().ToVector().ToArray()
            : Array.Empty<int>();
        for (int i = 0; i < oversampling && qualityImages.Count < count; i++)
        {
            if (passes[i] != 0)
            {
                qualityImages.Add(candidateImages.GetSlice(i));
            }
        }

        // If not enough quality images found, include the best ones available
        if (qualityImages.Count < count)
        {
            // Create pairs of (index, score) and sort by score
            var candidateScores = oversampling > 0
                ? Engine.TensorSlice(scores, [0, 0], [oversampling, 1]).Cast<double>().ToVector().ToArray()
                : Array.Empty<double>();
            var scoreIndexPairs = candidateScores.Select((score, index) => (index, score)).ToList();

            // Sort by score descending
            scoreIndexPairs.Sort((a, b) => b.score.CompareTo(a.score));

            // Add the best remaining images
            foreach (var pair in scoreIndexPairs)
            {
                if (qualityImages.Count >= count) break;

                // Check if this image is already included
                bool alreadyIncluded = qualityImages.Any(img => img.TensorEquals(candidateImages.GetSlice(pair.index)));
                if (!alreadyIncluded)
                {
                    qualityImages.Add(candidateImages.GetSlice(pair.index));
                }
            }
        }

        // Combine all quality images into a single tensor
        return Tensor<T>.Stack(qualityImages.ToArray());
    }

    /// <summary>
    /// Enables gradient penalty (WGAN-GP) for improved training stability.
    /// </summary>
    /// <param name="enable">Whether to enable gradient penalty.</param>
    /// <remarks>
    /// <para>
    /// Gradient penalty is a regularization technique used in Wasserstein GANs with Gradient Penalty (WGAN-GP).
    /// It enforces the Lipschitz constraint by penalizing the gradient norm deviation from 1, which stabilizes training.
    /// </para>
    /// <para><b>For Beginners:</b> This helps prevent training instability.
    ///
    /// Gradient penalty:
    /// - Adds a regularization term that keeps gradients under control
    /// - Prevents mode collapse (when the generator produces limited variety)
    /// - Improves convergence and stability
    /// - Is standard practice in modern GAN training (WGAN-GP)
    /// </para>
    /// </remarks>
    public void EnableGradientPenalty(bool enable = true) => EnableGradientPenalty(enable, _gradientPenaltyLambda);

    /// <summary>
    /// Enables WGAN-GP gradient penalty and overrides the penalty coefficient.
    /// </summary>
    /// <param name="enable">Whether to enable the penalty.</param>
    /// <param name="lambda">
    /// Penalty coefficient. Default 10.0 per Gulrajani et al. 2017 §4 — calibrated
    /// for image domains and shown to be insensitive within [1, 10]. Use a smaller
    /// value (e.g. 1.0–5.0) for very low-dimensional toy problems.
    /// </param>
    public void EnableGradientPenalty(bool enable, double lambda)
    {
        // Only validate lambda when actually enabling — a caller disabling
        // the penalty doesn't care about the magnitude argument and should
        // not be forced to pass a positive sentinel.
        if (enable && (lambda <= 0 || double.IsNaN(lambda) || double.IsInfinity(lambda)))
            throw new ArgumentOutOfRangeException(nameof(lambda), "λ must be finite and > 0.");
        if (_useGradientPenalty == enable && (!enable || _gradientPenaltyLambda == lambda)) return;

        // Penalized steps evaluate the current coefficient on the tape. The plain plan remains
        // available for its optimizer and for subsequent steps after disabling the penalty.
        if (enable) _gradientPenaltyLambda = lambda;
        _useGradientPenalty = enable;
    }

    /// <summary>
    /// Enables feature matching loss to encourage the generator to match statistics of real data.
    /// </summary>
    /// <param name="enable">Whether to enable feature matching.</param>
    /// <remarks>
    /// <para>
    /// Sets <see cref="UseFeatureMatching"/>. When <see cref="UseAuxiliaryLoss"/> is also enabled,
    /// training adds the feature-matching term to the generator's adversarial loss.
    /// </para>
    /// <para><b>For Beginners:</b> This helps the generator create more realistic data.
    ///
    /// Feature matching:
    /// - Makes the generator match patterns found in real data
    /// - Works at a deeper level than just fooling the discriminator
    /// - Improves diversity and realism of generated samples
    /// - Helps prevent mode collapse
    /// </para>
    /// </remarks>
    public void EnableFeatureMatching(bool enable = true)
    {
        UseFeatureMatching = enable;
    }

    /// <summary>
    /// Computes the auxiliary loss for the GAN, which includes gradient penalty and feature matching losses.
    /// </summary>
    /// <returns>The sum of the enabled terms for the last stored batch, or zero when
    /// <see cref="UseAuxiliaryLoss"/> is disabled or no batch has been stored.</returns>
    /// <remarks>
    /// <para>This diagnostic includes each term's individual weight and excludes the shared
    /// <see cref="AuxiliaryLossWeight"/>. Training applies each term in its own network's step.</para>
    /// <para>
    /// This method computes auxiliary losses that improve GAN training stability:
    /// - Gradient Penalty (WGAN-GP): Penalizes deviations from gradient norm of 1
    /// - Feature Matching: Encourages matching statistics of intermediate activations
    /// </para>
    /// <para><b>For Beginners:</b> This calculates extra losses that make training more stable.
    ///
    /// The auxiliary losses:
    /// - Gradient Penalty: Keeps the discriminator's gradients well-behaved
    /// - Feature Matching: Encourages realistic feature distributions
    /// - Combined, they prevent common GAN training problems like mode collapse
    /// - Make training more reliable and convergent
    /// </para>
    /// </remarks>
    public T ComputeAuxiliaryLoss()
    {
        if (!UseAuxiliaryLoss)
        {
            return NumOps.Zero;
        }

        T totalAuxLoss = NumOps.Zero;

        // Compute gradient penalty if enabled
        if (_useGradientPenalty)
        {
            _lastGradientPenalty = ComputeGradientPenalty();
            totalAuxLoss = NumOps.Add(totalAuxLoss, _lastGradientPenalty);
        }

        // Compute feature matching loss if enabled
        if (UseFeatureMatching)
        {
            _lastFeatureMatchingLoss = ComputeFeatureMatchingLoss();
            totalAuxLoss = NumOps.Add(totalAuxLoss, _lastFeatureMatchingLoss);
        }

        return totalAuxLoss;
    }

    /// <summary>
    /// Gets diagnostic information about the auxiliary losses.
    /// </summary>
    /// <returns>A dictionary containing diagnostic information about GAN training.</returns>
    /// <remarks>
    /// <para>
    /// This method provides insights into GAN training dynamics, including:
    /// - Generator and discriminator losses
    /// - Gradient penalty values
    /// - Feature matching statistics
    /// - Wasserstein distance estimates
    /// </para>
    /// <para><b>For Beginners:</b> This gives you information to track GAN training health.
    ///
    /// The diagnostics include:
    /// - Generator Loss: How well the generator is fooling the discriminator
    /// - Discriminator Loss: How well the discriminator is distinguishing real from fake
    /// - Gradient Penalty: The regularization term value
    /// - Feature Matching: How well features match between real and fake data
    /// - Wasserstein Distance: An estimate of the distribution distance (for WGAN)
    ///
    /// These help you:
    /// - Detect training instabilities early
    /// - Monitor convergence progress
    /// - Tune hyperparameters effectively
    /// - Diagnose issues like mode collapse
    /// </para>
    /// </remarks>
    public Dictionary<string, string> GetAuxiliaryLossDiagnostics()
    {
        var diagnostics = new Dictionary<string, string>
        {
            { "GeneratorLoss", _lastGeneratorLoss?.ToString() ?? "0" },
            { "DiscriminatorLoss", _lastDiscriminatorLoss?.ToString() ?? "0" },
            { "GradientPenalty", _lastGradientPenalty?.ToString() ?? "0" },
            { "FeatureMatchingLoss", _lastFeatureMatchingLoss?.ToString() ?? "0" },
            { "UseGradientPenalty", _useGradientPenalty.ToString() },
            { "UseFeatureMatching", UseFeatureMatching.ToString() }
        };

        // Estimate Wasserstein distance (difference between discriminator outputs for real and fake)
        if (_generatorLosses.Count > 0)
        {
            // Wasserstein distance approximation: D(real) - D(fake)
            // In practice, we use the discriminator loss as a proxy
            diagnostics["WassersteinDistanceEstimate"] = _lastDiscriminatorLoss?.ToString() ?? "0";
        }

        return diagnostics;
    }

    /// <summary>
    /// Gets diagnostic information about this component's state and behavior.
    /// Provides GAN-specific auxiliary loss diagnostics.
    /// </summary>
    /// <returns>
    /// A dictionary containing diagnostic metrics including auxiliary loss diagnostics
    /// from <see cref="GetAuxiliaryLossDiagnostics"/>.
    /// </returns>
    public Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = new Dictionary<string, string>();

        // Merge auxiliary loss diagnostics
        var auxDiagnostics = GetAuxiliaryLossDiagnostics();
        foreach (var kvp in auxDiagnostics)
        {
            diagnostics[kvp.Key] = kvp.Value;
        }

        return diagnostics;
    }

    /// <summary>
    /// Computes the gradient penalty for WGAN-GP using the most recent real / fake
    /// batches captured during training.
    /// </summary>
    /// <returns>The gradient penalty value, or zero if no batches have been observed yet.</returns>
    /// <remarks>
    /// Routes through the public <see cref="ComputeGradientPenalty(Tensor{T}, Tensor{T}, double)"/>
    /// implementation with the lambda configured via <see cref="EnableGradientPenalty(bool, double)"/>.
    /// Formula (Gulrajani et al. 2017 Eq. 3): λ · E[(‖∇D(x̂)‖₂ − 1)²] where
    /// <c>x̂ = εx + (1 − ε)G(z)</c> and <c>ε ~ U(0, 1)</c>. When the GAN has not yet
    /// observed a training batch (e.g. when <see cref="ComputeAuxiliaryLoss"/> is
    /// invoked before the first training step) the penalty contribution is zero
    /// rather than a fabricated constant — that's the only mathematically defensible
    /// answer in the absence of samples.
    /// </remarks>
    private T ComputeGradientPenalty()
    {
        var real = _lastRealBatch;
        var fake = _lastFakeBatch;
        if (real == null || fake == null)
            return NumOps.Zero;

        return _lastBatchCritic is { } critic
            ? ComputeGradientPenalty(real, fake, _gradientPenaltyLambda, images => critic(images, null))
            : ComputeGradientPenalty(real, fake, _gradientPenaltyLambda);
    }

    /// <summary>
    /// Gets metadata about the GAN model, including information about both generator and discriminator components.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the GAN.</returns>
    /// <remarks>
    /// <para>
    /// This method returns comprehensive metadata about the GAN, including its architecture, training state,
    /// and key parameters. This information is useful for model management, tracking experiments, and reporting.
    /// The metadata includes details about both the generator and discriminator networks, as well as
    /// optimization settings like the current learning rate.
    /// </para>
    /// <para><b>For Beginners:</b> This provides detailed information about the GAN's configuration and state.
    /// 
    /// The metadata includes:
    /// - What this model is and what it does (generate synthetic data)
    /// - The architecture details of both the generator and discriminator
    /// - Current training parameters like learning rate
    /// - The model's creation date and type
    /// 
    /// This information is useful for keeping track of different models,
    /// comparing experimental results, and documenting your work.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "GeneratorParameters", Generator.GetParameterCount() },
                { "DiscriminatorParameters", Discriminator.GetParameterCount() },
                { "TotalParameters", Generator.GetParameterCount() + Discriminator.GetParameterCount() },
                { "GeneratorArchitecture", Generator.GetModelMetadata() },
                { "DiscriminatorArchitecture", Discriminator.GetModelMetadata() },
                { "OptimizationType", "Adam" }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Gets named layer activations from the generator network.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();

        // Generator activations. Promote single-sample latent to batched
        // form so the generator's Dense → Reshape → Deconv stack reads the
        // leading axis as batch (=1), not as latentDim. Without this, the
        // ReshapeLayer that targets [channels, H, W] expands the
        // latentDim-element 1-D tensor against the inferred batch axis and
        // throws "Cannot reshape tensor with N elements to shape [N, C, H, W]"
        // — N matching the latent dim.
        var current = input;
        var genInputType = Generator.Architecture.InputType;
        int expectedGenRank = genInputType switch
        {
            InputType.OneDimensional => 1,
            InputType.TwoDimensional => 2,
            InputType.ThreeDimensional => 3,
            _ => 1
        };
        if (current.Rank == expectedGenRank)
        {
            var batched = new int[current.Rank + 1];
            batched[0] = 1;
            for (int j = 0; j < current.Rank; j++) batched[j + 1] = current.Shape[j];
            current = current.Reshape(batched);
        }
        for (int i = 0; i < Generator.Layers.Count; i++)
        {
            current = Generator.Layers[i].Forward(current);
            activations[$"Generator_Layer_{i}_{Generator.Layers[i].GetType().Name}"] = current.Clone();
        }

        // Discriminator activations (fed with generator output)
        var discInput = current;
        for (int i = 0; i < Discriminator.Layers.Count; i++)
        {
            discInput = Discriminator.Layers[i].Forward(discInput);
            activations[$"Discriminator_Layer_{i}_{Discriminator.Layers[i].GetType().Name}"] = discInput.Clone();
        }

        return activations;
    }

    /// <summary>
    /// The gradient penalty of WGAN-GP (Gulrajani et al. 2017, equation 3): <paramref name="lambda"/> times the mean squared
    /// deviation from 1 of the norm of the discriminator's input gradient, at random points between real and generated images.
    /// </summary>
    /// <param name="realSamples">The real images.</param>
    /// <param name="fakeSamples">As many generated images.</param>
    /// <param name="lambda">The weight of the penalty; 10 in the paper.</param>
    /// <returns>The weighted penalty.</returns>
    /// <remarks>
    /// Training includes the penalty in the discriminator step when both the penalty and
    /// <see cref="UseAuxiliaryLoss"/> are enabled. This diagnostic uses the current discriminator
    /// and the supplied <paramref name="lambda"/>, excluding the shared <see cref="AuxiliaryLossWeight"/>.
    /// <para><b>For Beginners:</b> It measures how abruptly the discriminator changes its mind between a real and a generated
    /// image. Keeping that change even makes training steadier.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when an argument is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the batches differ in size.</exception>
    public T ComputeGradientPenalty(Tensor<T> realSamples, Tensor<T> fakeSamples, double lambda = 10.0)
    {
        if (realSamples is null) throw new ArgumentNullException(nameof(realSamples));
        if (fakeSamples is null) throw new ArgumentNullException(nameof(fakeSamples));
        if (realSamples.Shape[0] != fakeSamples.Shape[0] || realSamples.Length != fakeSamples.Length)
            throw new ArgumentException("Real and fake samples must have the same batch size and shape.");
        return ComputeGradientPenalty(realSamples, fakeSamples, lambda, Discriminator.ForwardFrozenOnTape);
    }

    private T ComputeGradientPenalty(Tensor<T> realSamples, Tensor<T> fakeSamples, double lambda, Func<Tensor<T>, Tensor<T>> critic)
        => InInferenceMode(() => NumOps.Multiply(NumOps.FromDouble(lambda), WassersteinCriticStep<T>.GradientPenalty(
            Engine, realSamples, fakeSamples, critic, Random)[0]));

    /// <summary>
    /// The feature-matching loss of the last training batch: the mean squared distance between the discriminator's mean
    /// features of the real and the generated images, times <see cref="FeatureMatchingWeight"/>.
    /// </summary>
    /// <returns>The loss, or zero if no batch has been stored.</returns>
    /// <remarks>
    /// Training includes this term in the generator step when <see cref="UseFeatureMatching"/> and
    /// <see cref="UseAuxiliaryLoss"/> are both enabled. This diagnostic uses the current discriminator
    /// and excludes the shared <see cref="AuxiliaryLossWeight"/>.
    /// <para><b>For Beginners:</b> It tells you how far the "typical" generated image still is from the typical real one,
    /// seen through the discriminator's eyes.</para>
    /// </remarks>
    public T ComputeFeatureMatchingLoss()
    {
        if (_lastRealBatch is not { } real || _lastFakeBatch is not { } fake) return NumOps.Zero;
        return InInferenceMode(() =>
        {
            using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var distance = FeatureDistance(RememberedFeatures(real), RememberedFeatures(fake));
            return NumOps.Multiply(distance[0], NumOps.FromDouble(FeatureMatchingWeight));
        });
    }

    private List<Tensor<T>> RememberedFeatures(Tensor<T> images)
    {
        if (_lastBatchCritic is not { } critic) return DiscriminatorFeatures(images, FeatureLayers()).Features;
        var maps = new List<Tensor<T>>();
        critic(images, maps);
        var layers = FeatureLayers(maps.Count);
        return maps.Where((_, index) => Array.IndexOf(layers, index) >= 0).ToList();
    }

    private T InInferenceMode(Func<T> read)
    {
        bool wasTraining = Discriminator.IsTrainingMode;
        Discriminator.SetTrainingMode(false);
        try
        {
            return read();
        }
        finally
        {
            Discriminator.SetTrainingMode(wasTraining);
        }
    }

}

/// <summary>The moving average of a generator's weights and running statistics that GANs generate images with.</summary>
internal static class GeneratorAverage<T>
{
    /// <summary>A second network of the same architecture that starts as a copy of <paramref name="generator"/>.</summary>
    internal static NeuralNetworkBase<T> Create(NeuralNetworkArchitecture<T> architecture, NeuralNetworkBase<T> generator)
    {
        var average = new FeedForwardNeuralNetwork<T>(architecture, options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = 0.0 });
        Update(average, generator, 0.0);
        average.SetTrainingMode(false);
        return average;
    }

    /// <summary>average = decay * average + (1 - decay) * generator, for every weight and running statistic.</summary>
    internal static void Update(NeuralNetworkBase<T> average, NeuralNetworkBase<T> generator, double decay)
    {
        average.MaterializeParameters();
        generator.MaterializeParameters();
        var targets = Values(average);
        var sources = Values(generator);
        if (targets.Count != sources.Count)
            throw new InvalidOperationException(
                $"The averaged generator holds {targets.Count} tensors and the generator {sources.Count}; they must have the same layers.");

        var engine = AiDotNetEngine.Current;
        var numbers = MathHelper.GetNumericOperations<T>();
        T kept = numbers.FromDouble(decay), added = numbers.FromDouble(1.0 - decay);
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        for (int i = 0; i < targets.Count; i++)
        {
            AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(engine, targets[i], sources[i], kept, added);
            targets[i].IncrementVersion();
            engine.InvalidatePersistentTensor(targets[i]);
        }
    }

    private static List<Tensor<T>> Values(NeuralNetworkBase<T> network)
    {
        var values = new List<Tensor<T>>(TapeTrainingStep<T>.CollectParameters(network.Layers, structureVersion: -1));
        values.AddRange(network.CollectRegisteredBuffers());
        return values;
    }
}
