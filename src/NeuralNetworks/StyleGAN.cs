using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Models.Options;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Helpers;
using AiDotNet.NeuralNetworks.Layers;

using System.Linq;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a StyleGAN (Style-Based Generator Architecture for GANs) that generates
/// high-quality images with fine-grained control over image style at different levels.
/// </summary>
/// <remarks>
/// <para>
/// StyleGAN introduces several key innovations:
/// - Style-based generator with mapping network and synthesis network
/// - Adaptive Instance Normalization (AdaIN) for style injection
/// - Stochastic variation through noise injection
/// - Style mixing for disentangled control
/// - Progressive growing for high-resolution images
/// - State-of-the-art image quality
/// </para>
/// <para><b>For Beginners:</b> StyleGAN generates incredibly realistic images with fine control.
///
/// Key innovations:
/// - **Mapping Network**: Transforms random noise into style codes
/// - **Style Injection**: Injects style at each layer via AdaIN
/// - **Noise Injection**: Adds stochastic variation (hair, pores, etc.)
/// - **Style Mixing**: Combines styles from different sources
/// - **Progressive Growing**: Starts small, gradually adds detail
///
/// Architecture:
/// 1. Mapping Network (Z → W): Transforms latent code to intermediate space
/// 2. Synthesis Network: Generates image with style injection at each layer
/// 3. Each layer: Upsample → Conv → AdaIN → Noise → Conv → AdaIN → Noise
///
/// Why it's better:
/// - Exceptional image quality
/// - Disentangled style control (separate coarse/fine features)
/// - Style mixing (combine different sources)
/// - Perceptual path length is shorter
///
/// Applications:
/// - High-quality face generation
/// - Style transfer and manipulation
/// - Image editing and synthesis
/// - Creative AI applications
///
/// Reference: Karras et al., "A Style-Based Generator Architecture for
/// Generative Adversarial Networks" (2019)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new StyleGANOptions { };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 512 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var mappingNetworkArchitecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 8);
/// var synthesisNetworkArchitecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 1);
/// var discriminatorArchitecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 1);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new StyleGAN&lt;float&gt;(
///         mappingNetworkArchitecture, synthesisNetworkArchitecture,
///         discriminatorArchitecture,
///         latentSize: 512, intermediateLatentSize: 512,
///         inputType: InputType.OneDimensional))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Style-Based Generator Architecture for Generative Adversarial Networks", "https://arxiv.org/abs/1812.04948", Year = 2019, Authors = "Tero Karras, Samuli Laine, Timo Aila")]
public partial class StyleGAN<T> : ImageGeneratorModelLayoutBase<T>
{

    // MappingNetwork, SynthesisNetwork and Discriminator are discovered as sub-network members, in
    // declaration order, which is the order this hook used and therefore the serialization order.
    // Removed under AIDN082.
    private readonly StyleGANOptions _options;

    // One Adam per network, with the hyperparameters StyleGAN reuses from Progressive GAN (Karras et al.
    // 2018, appendix A.1). The mapping network's runs at a learning
    // rate two orders of magnitude lower. These replace three hand-written Adam loops whose moment
    // vectors were stepped with gradients no backward had produced.
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _mappingOptimizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _synthesisOptimizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _discriminatorOptimizer;

    private readonly double _initialLearningRate;

    /// <summary>
    /// The size of the latent code Z.
    /// </summary>
    private int _latentSize;

    /// <summary>
    /// The size of the intermediate latent code W.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The mapping network transforms Z to W, which typically has the same dimensionality.
    /// The W space is more disentangled than Z space.
    /// </para>
    /// <para><b>For Beginners:</b> W is a "better organized" version of random noise.
    ///
    /// - Z: Random input (entangled features)
    /// - W: Organized style codes (disentangled features)
    /// - W makes it easier to control specific aspects of the image
    /// </para>
    /// </remarks>
    private int _intermediateLatentSize;

    /// <summary>
    /// Gets the mapping network that transforms Z to W.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The mapping network is typically an 8-layer MLP that learns to map the input
    /// latent space Z to an intermediate latent space W with better disentanglement properties.
    /// </para>
    /// <para><b>For Beginners:</b> The "style organizer" network.
    ///
    /// Takes: Random noise (Z)
    /// Returns: Organized style codes (W)
    /// Why: W space has better separated features
    /// Result: Easier to control individual aspects
    /// </para>
    /// </remarks>
    public NeuralNetworkBase<T> MappingNetwork { get; private set; }

    /// <summary>
    /// Gets the synthesis network that generates images from styles.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The synthesis network applies styles at multiple resolutions through AdaIN.
    /// It starts from a learned constant and progressively generates higher resolutions.
    /// </para>
    /// <para><b>For Beginners:</b> The "image painter" network.
    ///
    /// Process:
    /// 1. Starts from a learned constant (4x4)
    /// 2. Applies style via AdaIN at each layer
    /// 3. Adds random noise for details
    /// 4. Upsamples to next resolution
    /// 5. Repeats until final resolution
    /// </para>
    /// </remarks>
    public NeuralNetworkBase<T> SynthesisNetwork { get; private set; }

    /// <summary>
    /// Gets the discriminator network.
    /// </summary>
    public NeuralNetworkBase<T> Discriminator { get; private set; }

    /// <summary>
    /// Enables style mixing during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Style mixing uses two random latent codes and switches between them
    /// at a random layer. This encourages the network to learn localized styles.
    /// </para>
    /// <para><b>For Beginners:</b> Style mixing combines different style sources.
    ///
    /// Example:
    /// - Use Style A for coarse features (face shape, pose)
    /// - Use Style B for fine features (hair texture, skin details)
    /// - Result: Face shape from A, details from B
    ///
    /// Benefits:
    /// - Prevents features from being tied together
    /// - Enables fine-grained control
    /// - Improves disentanglement
    /// </para>
    /// </remarks>
    private bool _enableStyleMixing;

    /// <summary>
    /// Probability of style mixing during training.
    /// </summary>
    private readonly double _styleMixingProbability;

    private ILossFunction<T> _lossFunction;

    // Stored under the constructor's own parameter names so the clone plan replays the constructor
    // with them. Without these it fell back to the model's outer Architecture for every sub-network.
    private readonly NeuralNetworkArchitecture<T> _mappingNetworkArchitecture;
    private readonly NeuralNetworkArchitecture<T> _synthesisNetworkArchitecture;
    private readonly NeuralNetworkArchitecture<T> _discriminatorArchitecture;

    /// <summary>
    /// Creates the combined StyleGAN architecture with correct dimension handling.
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateStyleGANArchitecture(
        int latentSize,
        NeuralNetworkArchitecture<T> synthesisNetworkArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType)
    {
        // Predict returns what the synthesis network generates, so that is the declared output. It was
        // the discriminator's output size -- a real/fake score, not an image.
        if (inputType == InputType.ThreeDimensional)
        {
            return new NeuralNetworkArchitecture<T>(
                inputType: inputType,
                taskType: NeuralNetworkTaskType.Generative,
                complexity: NetworkComplexity.VeryDeep,
                inputSize: 0,
                inputHeight: discriminatorArchitecture.InputHeight,
                inputWidth: discriminatorArchitecture.InputWidth,
                inputDepth: discriminatorArchitecture.InputDepth,
                outputSize: synthesisNetworkArchitecture.OutputSize,
                layers: null);
        }

        return new NeuralNetworkArchitecture<T>(
            inputType: inputType,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.VeryDeep,
            inputSize: latentSize,
            outputSize: synthesisNetworkArchitecture.OutputSize);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="StyleGAN{T}"/> class.
    /// </summary>
    /// <param name="mappingNetworkArchitecture">Architecture for the mapping network (Z → W).</param>
    /// <param name="synthesisNetworkArchitecture">Architecture for the synthesis network.</param>
    /// <param name="discriminatorArchitecture">Architecture for the discriminator.</param>
    /// <param name="latentSize">Size of input latent code Z.</param>
    /// <param name="intermediateLatentSize">Size of intermediate latent code W.</param>
    /// <param name="inputType">Input type.</param>
    /// <param name="options">Learning rate, style mixing, R1 weight and mapping-network learning-rate factor; defaults follow Karras et al. (2019).</param>
    /// <param name="lossFunction">Optional loss function.</param>
    public StyleGAN(
        NeuralNetworkArchitecture<T> mappingNetworkArchitecture,
        NeuralNetworkArchitecture<T> synthesisNetworkArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        int latentSize,
        int intermediateLatentSize,
        InputType inputType,
        StyleGANOptions? options = null,
        ILossFunction<T>? lossFunction = null)
        : base(CreateStyleGANArchitecture(latentSize, synthesisNetworkArchitecture, discriminatorArchitecture, inputType),
               lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Generative))
    {
        _options = options ?? new StyleGANOptions();
        _options.Validate();
        Options = _options;

        // Input validation
        if (mappingNetworkArchitecture is null)
        {
            throw new ArgumentNullException(nameof(mappingNetworkArchitecture), "Mapping network architecture cannot be null.");
        }

        if (synthesisNetworkArchitecture is null)
        {
            throw new ArgumentNullException(nameof(synthesisNetworkArchitecture), "Synthesis network architecture cannot be null.");
        }

        if (discriminatorArchitecture is null)
        {
            throw new ArgumentNullException(nameof(discriminatorArchitecture), "Discriminator architecture cannot be null.");
        }

        if (latentSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latentSize), latentSize, "Latent size must be positive.");
        }

        if (intermediateLatentSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(intermediateLatentSize), intermediateLatentSize, "Intermediate latent size must be positive.");
        }

        if (_options.InitialLearningRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(_options.InitialLearningRate), _options.InitialLearningRate, "Initial learning rate must be positive.");
        }

        if (_options.StyleMixingProbability < 0 || _options.StyleMixingProbability > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(_options.StyleMixingProbability), _options.StyleMixingProbability, "Style mixing probability must be in range [0, 1].");
        }

        _latentSize = latentSize;
        _intermediateLatentSize = intermediateLatentSize;
        _enableStyleMixing = _options.EnableStyleMixing;
        _styleMixingProbability = _options.StyleMixingProbability;
        _initialLearningRate = _options.InitialLearningRate;

        if (_options.R1Gamma < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options), _options.R1Gamma, "R1Gamma must be non-negative.");
        }

        if (_options.MappingLearningRateMultiplier <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options), _options.MappingLearningRateMultiplier,
                "MappingLearningRateMultiplier must be positive.");
        }

        _mappingNetworkArchitecture = mappingNetworkArchitecture;
        _synthesisNetworkArchitecture = synthesisNetworkArchitecture;
        _discriminatorArchitecture = discriminatorArchitecture;
        // The mapping network is the z -> w MLP (Karras et al. 2019, Sec. 2: eight fully-connected layers) whatever the
        // image shape: z and w are flat vectors, so it follows its own architecture's input type, not the image's. Building
        // it from the image input type made it a CNN on image GANs, which rejects the flat latent ("CNN requires 2D or 3D
        // input").
        MappingNetwork = CreateSubNetworkForInputType(mappingNetworkArchitecture, mappingNetworkArchitecture.InputType);
        SynthesisNetwork = CreateSynthesisNetwork(synthesisNetworkArchitecture, discriminatorArchitecture,
            intermediateLatentSize, _options.GeneratorChannels > 0 ? _options.GeneratorChannels : 32, inputType);
        Discriminator = CreateSubNetworkForInputType(discriminatorArchitecture, inputType);

        _mappingOptimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(MappingNetwork,
            CreatePaperAdamOptions(_initialLearningRate * _options.MappingLearningRateMultiplier));
        _synthesisOptimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(SynthesisNetwork,
            CreatePaperAdamOptions(_initialLearningRate));
        _discriminatorOptimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(Discriminator,
            CreatePaperAdamOptions(_initialLearningRate));

        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Generative);

        InitializeLayers();
    }

    /// <summary>
    /// Performs one training step for StyleGAN.
    /// </summary>
    /// <param name="realImages">Real images.</param>
    /// <param name="latentCodes">Random latent codes Z.</param>
    /// <returns>Tuple of (discriminator loss, generator loss).</returns>
    /// <remarks>
    /// <para>
    /// StyleGAN training follows the standard GAN training procedure but with
    /// the style-based generator. Style mixing is applied during training.
    /// </para>
    /// <para><b>For Beginners:</b> One round of StyleGAN training.
    ///
    /// Steps:
    /// 1. Map latent codes Z to style codes W
    /// 2. Optionally apply style mixing
    /// 3. Generate images using styles
    /// 4. Train discriminator on real/fake images
    /// 5. Train generator to fool discriminator
    /// </para>
    /// </remarks>
    public (T discriminatorLoss, T generatorLoss) TrainStep(
        Tensor<T> realImages,
        Tensor<T> latentCodes)
    {
        OwnTrainableWeights();
        MappingNetwork.SetTrainingMode(true);
        SynthesisNetwork.SetTrainingMode(true);
        Discriminator.SetTrainingMode(true);

        int batchSize = realImages.Shape[0];

        // Every step runs on its network's fused session with the step's tensors in its data. Style mixing is data
        // too: this step's second latent codes and its coarse/fine mask (all ones when the step does not mix, so the
        // second mapping contributes nothing). The styles and images the discriminator sees come from training-mode
        // forwards that record nothing and leave the generator's running statistics to its own steps.
        bool mixing = _enableStyleMixing && Random.NextDouble() < _styleMixingProbability;
        var mixLatents = mixing ? GenerateRandomLatentCodes(batchSize) : latentCodes;
        var mask = StyleMixingMask(batchSize, mixing);
        var noise = GenerateSynthesisNoise(batchSize);
        var styles = BlendStyles(ToStylesPlus(MapToStylesDetached(latentCodes)), ToStylesPlus(MapToStylesDetached(mixLatents)), mask);
        var synthesisInput = Engine.Concat(new[] { styles, noise }, 1);
        var fakeImages = SynthesisNetwork.ForwardForTrainingDetached(synthesisInput);
        int[] realShape = realImages._shape;
        int[] fakeShape = fakeImages._shape;
        int[] latentShape = latentCodes._shape;
        int[] maskShape = mask._shape;
        int[] noiseShape = noise._shape;
        int realLength = realImages.Length;
        int latentLength = latentCodes.Length;
        int maskLength = mask.Length;

        // ----- Discriminator: non-saturating logistic loss plus R1 (Karras et al. 2019) -----
        T discriminatorLoss = Discriminator.TrainObjectiveFused(
            Training.StepInputPacking<T>.Pack(realImages, fakeImages),
            packed =>
            {
                var real = Training.StepInputPacking<T>.Slice(packed, 0, realShape);
                var objective = Engine.TensorAdd(
                    Discriminator.BinaryCrossEntropyOnTape(Discriminator.ForwardForTraining(real), targetIsReal: true),
                    Discriminator.BinaryCrossEntropyOnTape(
                        Discriminator.ForwardForTraining(Training.StepInputPacking<T>.Slice(packed, realLength, fakeShape)),
                        targetIsReal: false));
                return _options.R1Gamma > 0 ? Engine.TensorAdd(objective, R1Penalty(real)) : objective;
            },
            _discriminatorOptimizer,
            eagerReason: _options.R1Gamma > 0 ? "R1 gradient penalty differentiates a nested tape (createGraph: true)" : null);

        // ----- Generator: the synthesis and mapping networks, trained by one loss at their own rates -----
        // Both differentiate the loss at this iteration's weights, each with its own optimizer. The mapping step runs
        // first, through the synthesis network as it stands. The synthesis network's gradient treats the styles as
        // data, so its step trains on the styles this iteration's mapping produced, before the mapping moved.
        MappingNetwork.TrainObjectiveFused(
            Training.StepInputPacking<T>.Pack(latentCodes, mixLatents, mask, noise),
            packed =>
            {
                var mixed = BlendStyles(
                    ToStylesPlus(MapToStyles(Training.StepInputPacking<T>.Slice(packed, 0, latentShape))),
                    ToStylesPlus(MapToStyles(Training.StepInputPacking<T>.Slice(packed, latentLength, latentShape))),
                    Training.StepInputPacking<T>.Slice(packed, 2 * latentLength, maskShape));
                var stepNoise = Training.StepInputPacking<T>.Slice(packed, 2 * latentLength + maskLength, noiseShape);
                var generated = SynthesisNetwork.ForwardForTraining(Engine.Concat(new[] { mixed, stepNoise }, 1));
                return Discriminator.BinaryCrossEntropyOnTape(Discriminator.ForwardFrozenOnTape(generated), targetIsReal: true);
            },
            _mappingOptimizer);
        T generatorLoss = SynthesisNetwork.TrainObjectiveFused(
            synthesisInput,
            stepStyles => Discriminator.BinaryCrossEntropyOnTape(
                Discriminator.ForwardFrozenOnTape(SynthesisNetwork.ForwardForTraining(stepStyles)), targetIsReal: true),
            _synthesisOptimizer);
        return (discriminatorLoss, generatorLoss);
    }

    /// <summary>
    /// Maps latent codes Z to style codes W on the active tape, flattened to [batch, features].
    /// </summary>
    /// <remarks>
    /// Goes through the same <see cref="ReshapeForCNN"/> that <see cref="Generate"/> uses, so training
    /// and inference run one forward path.
    /// </remarks>
    /// <summary>The styles for <paramref name="latentCodes"/>, from a forward that records nothing and leaves the mapping network's state.</summary>
    private Tensor<T> MapToStylesDetached(Tensor<T> latentCodes)
    {
        var styles = MappingNetwork.ForwardForTrainingDetached(ReshapeForCNN(latentCodes, MappingNetwork.Architecture));
        return styles.Shape.Length > 2
            ? Engine.Reshape(styles, new[] { styles.Shape[0], styles.Length / styles.Shape[0] })
            : styles;
    }
    private Tensor<T> MapToStyles(Tensor<T> latentCodes)
    {
        var styles = MappingNetwork.ForwardForTraining(ReshapeForCNN(latentCodes, MappingNetwork.Architecture));
        if (styles.Shape.Length > 2)
        {
            int batchSize = styles.Shape[0];
            styles = Engine.Reshape(styles, new[] { batchSize, styles.Length / batchSize });
        }

        return styles;
    }

    /// <summary>
    /// The R1 regulariser, (gamma / 2) * E[ ||grad_x D(x)||^2 ] over real images (Mescheder et al. 2018),
    /// which Karras et al. 2019 pair with the non-saturating loss (gamma = 10).
    /// </summary>
    /// <remarks>
    /// The inner tape takes the discriminator's gradient with respect to its input with
    /// <c>createGraph: true</c>, so the outer discriminator tape can differentiate the penalty back
    /// into the discriminator's weights -- the same construction WGAN-GP's gradient penalty uses.
    /// </remarks>
    private Tensor<T> R1Penalty(Tensor<T> realImages)
    {
        // Nothing is recorded during a step's shape warm-up (an unrecorded forward whose value is discarded), so the
        // inner tape would have no operations to differentiate. The penalty only matters to a recorded objective.
        if (!AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>())
            return new Tensor<T>(new[] { 1 });

        // Outside the step arena: the input gradients the inner tape builds outlive that tape, and an arena may
        // reissue a step's tensors at a tape boundary (AiDotNet.Tensors 0.135.0+). Under a training arena the next
        // step's backward read reissued buffers and threw (index out of range; "Multiples length (1) must match
        // tensor dimensions (3)").
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        int batchSize = realImages.Shape[0];
        var realInput = new Tensor<T>(realImages.Shape.ToArray());
        realImages.AsSpan().CopyTo(realInput.AsWritableSpan());

        Tensor<T> inputGradients;
        using (var innerTape = new GradientTape<T>())
        {
            var scores = Discriminator.ForwardForTraining(realInput);
            var summed = Engine.ReduceSum(scores, Enumerable.Range(0, scores.Shape.Length).ToArray(), keepDims: false);
            var gradients = innerTape.ComputeGradients(summed, new[] { realInput }, createGraph: true);
            inputGradients = gradients.TryGetValue(realInput, out var gradient)
                ? gradient
                : new Tensor<T>(realInput.Shape.ToArray());
        }

        var flattened = Engine.Reshape(inputGradients, new[] { batchSize, inputGradients.Length / batchSize });
        var squaredNorm = Engine.ReduceSum(Engine.TensorMultiply(flattened, flattened), new[] { 1 }, keepDims: false);
        var meanSquaredNorm = Engine.ReduceMean(squaredNorm, new[] { 0 }, keepDims: false);
        return Engine.TensorMultiplyScalar(meanSquaredNorm, NumOps.FromDouble(_options.R1Gamma / 2.0));
    }

    /// <summary>
    /// Adam with beta1 = 0, beta2 = 0.99 and epsilon = 1e-8: the Progressive GAN settings (Karras et al. 2018,
    /// appendix A.1), which StyleGAN states it reuses (Karras et al. 2019, appendix C).
    /// </summary>
    private static AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> CreatePaperAdamOptions(double learningRate)
        => new()
        {
            InitialLearningRate = learningRate,
            Beta1 = 0.0,
            Beta2 = 0.99,
            Epsilon = 1e-8,
        };

    /// <summary>
    /// Mixes two sets of per-layer styles at a random layer index.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Style mixing combines coarse and fine features.
    ///
    /// Process:
    /// - Pick a random "mixing point" (a synthesis layer)
    /// - Use Style A for the layers before the mixing point (coarse features)
    /// - Use Style B for the layers from the mixing point on (fine features)
    /// - Result: Face shape from A, details from B
    /// </para>
    /// </remarks>
    private Tensor<T> MixStyles(Tensor<T> styles1, Tensor<T> styles2)
    {
        if (styles1.Shape[0] != styles2.Shape[0])
        {
            throw new ArgumentException(
                $"Batch size mismatch: styles1 has {styles1.Shape[0]} samples, styles2 has {styles2.Shape[0]} samples.");
        }
        return BlendStyles(styles1, styles2, StyleMixingMask(styles1.Shape[0], mix: true));
    }

    /// <summary>
    /// The coarse-layer mask of one mixing draw over the per-layer styles, [batch, NumStyles * w]: ones on the w of
    /// the synthesis layers before a crossover layer drawn uniformly from [1, NumStyles) (StyleGAN2's
    /// <c>cutoff = randint(1, num_ws)</c>), zeros after. All ones when the step does not mix.
    /// </summary>
    private Tensor<T> StyleMixingMask(int batchSize, bool mix)
    {
        var synthesis = (StyleSynthesisNetwork)SynthesisNetwork;
        int numStyles = synthesis.NumStyles;
        int styleDimension = synthesis.StyleDimension;
        int crossover = numStyles;
        if (mix && numStyles >= 2)
            crossover = Random.Next(1, numStyles);

        // 1 on the columns of the first `crossover` layers' w, 0 on the rest.
        int width = numStyles * styleDimension;
        var coarseColumns = Engine.TensorLessThan(Engine.TensorArange<T>(0, width, 1), NumOps.FromDouble(crossover * styleDimension));
        return Engine.TensorTile(Engine.Reshape(coarseColumns, new[] { 1, width }), new[] { batchSize, 1 });
    }

    /// <summary>
    /// One w per synthesis layer, [batch, NumStyles * w]: the mapping output fitted to the intermediate latent size
    /// and repeated for every layer (the W+ layout style mixing edits).
    /// </summary>
    private Tensor<T> ToStylesPlus(Tensor<T> mappedStyles)
    {
        var synthesis = (StyleSynthesisNetwork)SynthesisNetwork;
        return BroadcastStyle(FitWidth(mappedStyles, synthesis.StyleDimension), synthesis.NumStyles);
    }

    /// <summary>Per-pixel Gaussian noise for every noise layer of the synthesis network, [batch, NoiseLength].</summary>
    private Tensor<T> GenerateSynthesisNoise(int batchSize)
    {
        int length = ((StyleSynthesisNetwork)SynthesisNetwork).NoiseLength;
        return Tensor<T>.FromVector(
            Engine.GenerateGaussianNoise<T>(batchSize * length, NumOps.Zero, NumOps.One, Random.Next()),
            [batchSize, length]);
    }

    /// <summary>
    /// The noise of a prediction, [batch, NoiseLength]: one fixed draw for every image, as the reference generates with
    /// <c>noise_mode='const'</c>, so a prediction is repeatable and a clone's is the same.
    /// </summary>
    private Tensor<T> ConstantSynthesisNoise(int batchSize)
    {
        int length = ((StyleSynthesisNetwork)SynthesisNetwork).NoiseLength;
        var noise = Tensor<T>.FromVector(Engine.GenerateGaussianNoise<T>(length, NumOps.Zero, NumOps.One, 0), [1, length]);
        return batchSize == 1 ? noise : Engine.TensorTile(noise, new[] { batchSize, 1 });
    }

    /// <summary>Rows fitted to <paramref name="width"/> features by cycling or trimming, as engine ops.</summary>
    private static Tensor<T> FitWidth(Tensor<T> input, int width)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int batch = input.Rank >= 2 ? input.Shape[0] : 1;
        var rows = input.Rank == 2 ? input : engine.Reshape(input, new[] { batch, input.Length / batch });
        int features = rows.Shape[1];
        if (features == width) return rows;
        int repeats = (width + features - 1) / features;
        var tiled = repeats > 1 ? engine.TensorTile(rows, new[] { 1, repeats }) : rows;
        return engine.TensorSlice(tiled, new[] { 0, 0 }, new[] { batch, width });
    }

    /// <summary>[batch, w] repeated for every synthesis layer: [batch, layers * w].</summary>
    private static Tensor<T> BroadcastStyle(Tensor<T> style, int layers)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int batch = style.Shape[0];
        int width = style.Shape[1];
        var repeated = engine.TensorTile(engine.Reshape(style, new[] { batch, 1, width }), new[] { 1, layers, 1 });
        return engine.Reshape(repeated, new[] { batch, layers * width });
    }

    /// <summary>
    /// The style-based synthesis network for the image the discriminator takes: [depth, height, width] of the
    /// discriminator's input when it describes an image of the synthesis output size, otherwise a 1 x 1 x size row.
    /// </summary>
    private NeuralNetworkBase<T> CreateSynthesisNetwork(
        NeuralNetworkArchitecture<T> synthesisArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        int styleDimension,
        int channels,
        InputType inputType)
    {
        // The synthesis network is the built-in style-modulated chain (constant input, modulated convolutions,
        // noise, toRGB); a caller-supplied layer list cannot receive per-layer styles, so refuse it rather than
        // silently replacing it.
        if (synthesisArchitecture.Layers is { Count: > 0 })
        {
            throw new ArgumentException(
                "StyleGAN builds its own style-modulated synthesis layers; explicit Layers on the synthesis " +
                "architecture are not supported. Configure the synthesis network through its OutputSize and " +
                "the options (GeneratorChannels) instead.",
                nameof(synthesisArchitecture));
        }

        int size = synthesisArchitecture.OutputSize > 0
            ? synthesisArchitecture.OutputSize
            : discriminatorArchitecture.InputDepth * discriminatorArchitecture.InputHeight * discriminatorArchitecture.InputWidth;
        int imageChannels = 1, height = 1, width = size;
        int depth = Math.Max(1, discriminatorArchitecture.InputDepth);
        if (discriminatorArchitecture.InputHeight > 0 && discriminatorArchitecture.InputWidth > 0
            && depth * discriminatorArchitecture.InputHeight * discriminatorArchitecture.InputWidth == size)
        {
            imageChannels = depth;
            height = discriminatorArchitecture.InputHeight;
            width = discriminatorArchitecture.InputWidth;
        }

        if (size <= 0)
        {
            throw new ArgumentException("The synthesis network architecture must declare its output size.",
                nameof(synthesisArchitecture));
        }

        return new StyleSynthesisNetwork(styleDimension, channels, imageChannels, height, width,
            flatOutput: inputType != InputType.ThreeDimensional,
            NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Generative));
    }

    /// <summary>
    /// styles1 on the coarse layers and styles2 on the fine ones, blended with the mask rather than copied: training
    /// passes tape-tracked styles through here, and an element copy severed the gradient back to the mapping network.
    /// </summary>
    private Tensor<T> BlendStyles(Tensor<T> styles1, Tensor<T> styles2, Tensor<T> coarseMask)
    {
        var ones = new Tensor<T>(coarseMask._shape);
        Engine.TensorFill(ones, NumOps.One);
        var fineMask = Engine.TensorSubtract(ones, coarseMask);
        return Engine.TensorAdd(Engine.TensorMultiply(styles1, coarseMask), Engine.TensorMultiply(styles2, fineMask));
    }
    /// <summary>
    /// Generates images from latent codes.
    /// </summary>
    /// <remarks>
    /// z is mapped to w, w drives every modulated layer of the style-based synthesis network (one w per layer),
    /// and fresh per-pixel noise is drawn for every noise layer, so two calls with the same z differ in their
    /// stochastic detail.
    /// </remarks>
    /// <param name="latentCodes">Latent codes Z. Can be any rank - will be reshaped/padded as needed.</param>
    /// <returns>Generated images.</returns>
    public Tensor<T> Generate(Tensor<T> latentCodes) => Generate(latentCodes, GenerateSynthesisNoise);

    private Tensor<T> Generate(Tensor<T> latentCodes, Func<int, Tensor<T>> synthesisNoise)
    {
        MappingNetwork.SetTrainingMode(false);
        SynthesisNetwork.SetTrainingMode(false);

        // Reshape latent codes for CNN mapping network
        // CNN expects 4D input [N, C, H, W]
        var reshapedLatent = ReshapeForCNN(latentCodes, MappingNetwork.Architecture);

        var styles = ToStylesPlus(MappingNetwork.Predict(reshapedLatent));
        var noise = synthesisNoise(styles.Shape[0]);

        // One w per synthesis layer, then the noise of every noise layer.
        return SynthesisNetwork.Predict(Engine.Concat(new[] { styles, noise }, 1));
    }

    /// <summary>
    /// Reshapes any-rank tensor to match CNN architecture input requirements.
    /// Handles padding/tiling if input has fewer elements than required.
    /// </summary>
    private Tensor<T> ReshapeForCNN(Tensor<T> input, NeuralNetworkArchitecture<T> architecture)
    {
        // Already 4D - return as-is
        if (input.Shape.Length == 4)
        {
            return input;
        }

        // Already 3D [C, H, W] - add batch dimension
        if (input.Shape.Length == 3)
        {
            return Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
        }

        // Calculate expected input size from architecture
        int expectedDepth = architecture.InputDepth;
        int expectedHeight = architecture.InputHeight;
        int expectedWidth = architecture.InputWidth;
        int expectedElements = expectedDepth * expectedHeight * expectedWidth;
        if (expectedElements <= 0)
        {
            return input;
        }

        // Get batch size and input elements
        int batchSize = input.Shape.Length == 1 ? 1 : input.Shape[0];
        int inputElements = input.Shape.Length == 1 ? input.Shape[0] : input.Shape[1];
        var rows = input.Shape.Length == 1 ? Engine.Reshape(input, new[] { 1, inputElements }) : input;

        // Every step is an Engine op because training passes tape-tracked tensors through here; the
        // element-by-element copy this replaces severed the gradient between the two networks. Tiling
        // then trimming along the feature axis reproduces the old cycle through the input elements.
        if (inputElements != expectedElements)
        {
            int repeats = (expectedElements + inputElements - 1) / inputElements;
            var tiled = repeats > 1 ? Engine.TensorTile(rows, new[] { 1, repeats }) : rows;
            rows = Engine.TensorSlice(tiled, new[] { 0, 0 }, new[] { batchSize, expectedElements });
        }

        return Engine.Reshape(rows, new[] { batchSize, expectedDepth, expectedHeight, expectedWidth });
    }

    /// <summary>
    /// Generates images with style mixing.
    /// </summary>
    /// <param name="latentCodes1">First set of latent codes (for coarse features). Can be any rank.</param>
    /// <param name="latentCodes2">Second set of latent codes (for fine features). Can be any rank.</param>
    /// <returns>Generated images with mixed styles.</returns>
    public Tensor<T> GenerateWithStyleMixing(Tensor<T> latentCodes1, Tensor<T> latentCodes2)
    {
        MappingNetwork.SetTrainingMode(false);
        SynthesisNetwork.SetTrainingMode(false);

        // Reshape latent codes for CNN mapping network
        var reshapedLatent1 = ReshapeForCNN(latentCodes1, MappingNetwork.Architecture);
        var reshapedLatent2 = ReshapeForCNN(latentCodes2, MappingNetwork.Architecture);

        var styles1 = ToStylesPlus(MappingNetwork.Predict(reshapedLatent1));
        var styles2 = ToStylesPlus(MappingNetwork.Predict(reshapedLatent2));

        // w1 drives the synthesis layers before a random crossover layer, w2 the rest.
        var mixedStyles = MixStyles(styles1, styles2);
        var noise = GenerateSynthesisNoise(mixedStyles.Shape[0]);
        return SynthesisNetwork.Predict(Engine.Concat(new[] { mixedStyles, noise }, 1));
    }

    /// <summary>
    /// Generates random latent codes using vectorized Gaussian noise generation.
    /// Uses Engine.GenerateGaussianNoise for SIMD/GPU acceleration.
    /// </summary>
    public Tensor<T> GenerateRandomLatentCodes(int batchSize)
    {
        if (batchSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize),
                $"Batch size must be positive, got {batchSize}.");
        }

        var totalElements = batchSize * _latentSize;
        var mean = NumOps.Zero;
        var stddev = NumOps.One;

        // Use Engine's vectorized Gaussian noise generation
        // From the model's seeded stream: unseeded, the engine drew from a process-shared generator, so two
        // identically seeded models trained on different noise.
        var noiseVector = Engine.GenerateGaussianNoise<T>(totalElements, mean, stddev, Random.Next());

        // Reshape to [batchSize, latentSize]
        return Tensor<T>.FromVector(noiseVector, [batchSize, _latentSize]);
    }

    protected override void InitializeLayers() { }

    /// <inheritdoc/>
    /// <remarks>
    /// The model's own Layers list is empty: its layers live in the mapping, synthesis and discriminator
    /// networks. Each is read on what feeds it in <see cref="Generate"/>, and the discriminator on the image.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var result = new Dictionary<string, Tensor<T>>();
        MappingNetwork.SetTrainingMode(false);
        SynthesisNetwork.SetTrainingMode(false);

        var latent = ReshapeForCNN(input, MappingNetwork.Architecture);
        foreach (var kv in MappingNetwork.GetNamedLayerActivations(latent))
            result["Mapping/" + kv.Key] = kv.Value;

        var stylesPlus = ToStylesPlus(MappingNetwork.Predict(latent));
        var styles = Engine.Concat(new[] { stylesPlus, ConstantSynthesisNoise(stylesPlus.Shape[0]) }, 1);
        foreach (var kv in SynthesisNetwork.GetNamedLayerActivations(styles))
            result["Synthesis/" + kv.Key] = kv.Value;

        var image = SynthesisNetwork.Predict(styles);
        foreach (var kv in Discriminator.GetNamedLayerActivations(ReshapeForCNN(image, Discriminator.Architecture)))
            result["Discriminator/" + kv.Key] = kv.Value;
        return result;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Generate(input, ConstantSynthesisNoise);
    }

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        TrainStep(
            WithBatchAxis(expectedOutput, Discriminator.Architecture.InputType),
            WithBatchAxis(input, MappingNetwork.Architecture.InputType));

        return true;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "MappingNetworkParameters", MappingNetwork.GetParameterCount() },
                { "SynthesisNetworkParameters", SynthesisNetwork.GetParameterCount() },
                { "DiscriminatorParameters", Discriminator.GetParameterCount() },
                { "LatentSize", _latentSize },
                { "IntermediateLatentSize", _intermediateLatentSize },
                { "StyleMixingEnabled", _enableStyleMixing }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }





    // UpdateParameters split the vector between MappingNetwork, SynthesisNetwork and Discriminator;
    // GetExtraTrainableLayers yields those three in the same order, so the base reproduces the
    // split. Removed under AIDN082.
    /// <summary>
    /// StyleGAN's style-based synthesis network: a learned constant, then style-modulated convolutions
    /// with per-channel noise, doubling the resolution from block to block, and a final toRGB.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The layout is StyleGAN2's "orig" generator (Karras et al. 2020, fig. 2 and appendix): the first block
    /// at the base resolution has one 3x3 modulated convolution on the constant; every later block upsamples
    /// and applies two; a 1x1 modulated, non-demodulated toRGB produces the image. Every modulated layer takes
    /// its own w, so the network has <see cref="NumStyles"/> style inputs and style mixing switches them by
    /// layer index.
    /// </para>
    /// <para>
    /// Input, flattened per sample: either <c>[NumStyles * StyleDimension + NoiseLength]</c> (one w per layer
    /// followed by every noise layer's per-pixel noise, row-major, the form <see cref="StyleGAN{T}"/> passes),
    /// <c>[NumStyles * StyleDimension]</c> (fresh noise is drawn), or any other width, which is fitted to one w
    /// broadcast to every layer.
    /// </para>
    /// </remarks>
    [ModelDomain(ModelDomain.Vision)]
    [ModelDomain(ModelDomain.Generative)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.GAN)]
    [ModelTask(ModelTask.Generation)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Analyzing and Improving the Image Quality of StyleGAN", "https://arxiv.org/abs/1912.04958", Year = 2020, Authors = "Tero Karras, Samuli Laine, Miika Aittala, Janne Hellsten, Jaakko Lehtinen, Timo Aila")]
    private sealed partial class StyleSynthesisNetwork : ImageGeneratorModelLayoutBase<T>
    {
        private readonly int _styleDimension;
        private readonly int _channels;
        private readonly int _imageChannels;
        private readonly int _height;
        private readonly int _width;
        private readonly int _upsamplings;
        private readonly bool _flatOutput;

        public StyleSynthesisNetwork(
            int styleDimension, int channels, int imageChannels, int height, int width, bool flatOutput,
            ILossFunction<T> lossFunction)
            : base(new NeuralNetworkArchitecture<T>(
                    inputType: InputType.OneDimensional,
                    taskType: NeuralNetworkTaskType.Generative,
                    inputSize: styleDimension,
                    outputSize: imageChannels * height * width),
                lossFunction)
        {
            _styleDimension = styleDimension;
            _channels = channels;
            _imageChannels = imageChannels;
            _height = height;
            _width = width;
            _flatOutput = flatOutput;

            // As many 2x steps as keep both sides whole and the base at least 4 pixels (StyleGAN's 4x4 constant).
            int upsamplings = 0;
            while ((height >> (upsamplings + 1)) << (upsamplings + 1) == height
                   && (width >> (upsamplings + 1)) << (upsamplings + 1) == width
                   && Math.Min(height >> (upsamplings + 1), width >> (upsamplings + 1)) >= 4)
            {
                upsamplings++;
            }

            _upsamplings = upsamplings;
            InitializeLayers();
        }

        /// <summary>Number of modulated layers, each with its own w.</summary>
        public int NumStyles => 2 * _upsamplings + 2;

        /// <summary>Per-sample noise values: one image per noise layer at its resolution.</summary>
        public int NoiseLength
        {
            get
            {
                int baseArea = (_height >> _upsamplings) * (_width >> _upsamplings);
                int total = baseArea;
                for (int block = 1; block <= _upsamplings; block++)
                {
                    total += 2 * baseArea << (2 * block);
                }

                return total;
            }
        }

        public int StyleDimension => _styleDimension;

        protected override void InitializeLayers()
        {
            if (Layers.Count > 0) return;
            int baseHeight = _height >> _upsamplings;
            int baseWidth = _width >> _upsamplings;
            Layers.Add(new LearnedConstantInputLayer<T>(_channels, baseHeight, baseWidth));
            Layers.Add(new ModulatedConv2DLayer<T>(_channels, _channels, 3, _styleDimension));
            for (int block = 1; block <= _upsamplings; block++)
            {
                Layers.Add(new ModulatedConv2DLayer<T>(_channels, _channels, 3, _styleDimension, upsample: true));
                Layers.Add(new ModulatedConv2DLayer<T>(_channels, _channels, 3, _styleDimension));
            }

            Layers.Add(new ModulatedConv2DLayer<T>(_channels, _imageChannels, 1, _styleDimension,
                demodulate: false, useNoise: false, activationFunction: new IdentityActivation<T>()));
        }

        public override bool SupportsTraining => true;

        protected override Tensor<T> PredictCore(Tensor<T> input) => Synthesize(input, activations: null);

        public override Tensor<T> ForwardForTraining(Tensor<T> input) => Synthesize(input, activations: null);

        public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        {
            var activations = new Dictionary<string, Tensor<T>>();
            Synthesize(input, activations);
            return activations;
        }

        private Tensor<T> Synthesize(Tensor<T> input, Dictionary<string, Tensor<T>>? activations)
        {
            int batch = input.Rank >= 2 ? input.Shape[0] : 1;
            var rows = input.Rank == 2 ? input : Engine.Reshape(input, new[] { batch, input.Length / batch });
            int features = rows.Shape[1];
            int stylesLength = NumStyles * _styleDimension;
            int noiseLength = NoiseLength;

            Tensor<T> styles;
            Tensor<T>? noise = null;
            if (features == stylesLength + noiseLength)
            {
                styles = Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { batch, stylesLength });
                noise = Engine.TensorSlice(rows, new[] { 0, stylesLength }, new[] { batch, noiseLength });
            }
            else if (features == stylesLength)
            {
                styles = rows;
            }
            else
            {
                styles = BroadcastStyle(FitWidth(rows, _styleDimension), NumStyles);
            }

            var x = Layers[0].Forward(rows);
            if (activations is not null) activations[$"Layer_0_{Layers[0].GetType().Name}"] = x.Clone();
            int height = _height >> _upsamplings;
            int width = _width >> _upsamplings;
            int noiseOffset = 0;
            for (int i = 1; i < Layers.Count; i++)
            {
                var layer = (ModulatedConv2DLayer<T>)Layers[i];
                layer.SetStyle(Engine.TensorSlice(styles, new[] { 0, (i - 1) * _styleDimension }, new[] { batch, _styleDimension }));
                if (layer.Upsample)
                {
                    height *= 2;
                    width *= 2;
                }

                if (layer.UseNoise)
                {
                    int area = height * width;
                    layer.SetNoise(noise is null
                        ? null
                        : Engine.Reshape(
                            Engine.TensorSlice(noise, new[] { 0, noiseOffset }, new[] { batch, area }),
                            new[] { batch, 1, height, width }));
                    noiseOffset += area;
                }

                x = layer.Forward(x);
                if (activations is not null) activations[$"Layer_{i}_{layer.GetType().Name}"] = x.Clone();
            }

            return _flatOutput ? Engine.Reshape(x, new[] { batch, _imageChannels * _height * _width }) : x;
        }

        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "NumStyles", NumStyles },
                    { "StyleDimension", _styleDimension },
                    { "Channels", _channels },
                    { "ImageShape", new[] { _imageChannels, _height, _width } },
                    { "LayerCount", Layers.Count },
                },
                ModelDataProvider = () => SerializeForMetadata()
            };
        }
    }
}
