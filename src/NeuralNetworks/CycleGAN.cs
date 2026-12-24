using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a CycleGAN for unpaired image-to-image translation.
/// </summary>
/// <remarks>
/// <para>
/// CycleGAN enables image-to-image translation without paired training data:
/// - Uses two generators (A→B and B→A) and two discriminators
/// - Enforces cycle consistency: A→B→A should equal A
/// - Works without paired examples (e.g., can learn horses→zebras from separate collections)
/// - Uses adversarial loss + cycle consistency loss + identity loss
/// </para>
/// <para><b>For Beginners:</b> CycleGAN translates images without matched pairs.
///
/// Key innovation:
/// - Doesn't need paired training data
/// - Learns from two separate collections of images
/// - Example: Photos of horses + Photos of zebras → can convert horses to zebras
///
/// How it works:
/// - Two generators: G (A→B) and F (B→A)
/// - Two discriminators: D_A and D_B
/// - Cycle consistency: G(F(B)) ≈ B and F(G(A)) ≈ A
/// - This prevents mode collapse and maintains content
///
/// Applications:
/// - Style transfer (Monet → Photo, Photo → Monet)
/// - Season transfer (Summer → Winter)
/// - Object transfiguration (Horse → Zebra)
/// - Domain adaptation
///
/// Reference: Zhu et al., "Unpaired Image-to-Image Translation using
/// Cycle-Consistent Adversarial Networks" (2017)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Two unpaired sets of images, [batch, channels, height, width], scaled to [-1, 1].
/// var horses = Tensor&lt;float&gt;.CreateRandom(4, 3, 256, 256);
/// var zebras = Tensor&lt;float&gt;.CreateRandom(4, 3, 256, 256);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new CycleGAN&lt;float&gt;())
///     .Build(horses, zebras);
/// var painted = result.Predict(horses);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.StyleTransfer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks", "https://arxiv.org/abs/1703.10593", Year = 2017, Authors = "Jun-Yan Zhu, Taesung Park, Phillip Isola, Alexei A. Efros")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.0002, Beta1 = 0.5, Beta2 = 0.999, ReferenceBatchSize = 1,
                Source = "Zhu et al. 2017, Sec. 4: the Adam solver at a learning rate of 0.0002 with a "
                        + "batch size of 1, held for 100 epochs and then decayed linearly to zero over "
                        + "the next 100; beta1 0.5 is the authors' implementation's. The model builds "
                        + "that schedule from its options.")]
public partial class CycleGAN<T> : ImageTranslationModelLayoutBase<T>
{
    // The four networks are discovered as sub-network members in declaration order, which is also the order they are
    // saved in.
    private readonly CycleGANOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _generatorOptimizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _discriminatorOptimizer;

    // Under the constructor's parameter names, so that a clone is built with them.
    private readonly NeuralNetworkArchitecture<T> _generatorAtoB;
    private readonly NeuralNetworkArchitecture<T> _generatorBtoA;
    private readonly NeuralNetworkArchitecture<T> _discriminatorA;
    private readonly NeuralNetworkArchitecture<T> _discriminatorB;

    // Generated images the discriminators see again. A loaded or cloned model starts with empty ones.
    private readonly GeneratedImagePool<T> _generatedA;
    private readonly GeneratedImagePool<T> _generatedB;

    private T _lastGeneratorLoss = MathHelper.GetNumericOperations<T>().Zero;
    private T _lastDiscriminatorLoss = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>Gets the generator that turns images of domain A into domain B.</summary>
    public NeuralNetworkBase<T> GeneratorAtoB { get; private set; }

    /// <summary>Gets the generator that turns images of domain B into domain A.</summary>
    public NeuralNetworkBase<T> GeneratorBtoA { get; private set; }

    /// <summary>Gets the discriminator that judges images of domain A.</summary>
    public NeuralNetworkBase<T> DiscriminatorA { get; private set; }

    /// <summary>Gets the discriminator that judges images of domain B.</summary>
    public NeuralNetworkBase<T> DiscriminatorB { get; private set; }

    /// <summary>Creates the published CycleGAN model and its default optimizers.</summary>
    public CycleGAN() : this(null) { }

    /// <summary>Creates the configured networks and their default Adam optimizers.</summary>
    public CycleGAN(CycleGANOptions? options) : this(options, null, null) { }

    /// <summary>Creates CycleGAN with the networks that <paramref name="options"/> describe.</summary>
    /// <param name="options">The settings; the published ones when null. Domain A has the input channels, domain B the output channels.</param>
    /// <param name="generatorOptimizer">The optimizer of both generators; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The optimizer of both discriminators; Adam with the configured rates when null.</param>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range or the settings do not fit together.</exception>
    public CycleGAN(
        CycleGANOptions? options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer)
        : this(PublishedGenerator(options ??= new CycleGANOptions(), options.InputChannels, options.OutputChannels, "generatorAtoB"),
            PublishedGenerator(options, options.OutputChannels, options.InputChannels, "generatorBtoA"),
            ImageTranslationNetworks<T>.Discriminator(options, options.InputChannels, "discriminatorA"),
            ImageTranslationNetworks<T>.Discriminator(options, options.OutputChannels, "discriminatorB"),
            InputType.ThreeDimensional, options, generatorOptimizer, discriminatorOptimizer)
    {
    }

    /// <summary>Creates CycleGAN with networks of your own.</summary>
    /// <param name="generatorAtoB">The generator from domain A to domain B.</param>
    /// <param name="generatorBtoA">The generator from domain B to domain A.</param>
    /// <param name="discriminatorA">The discriminator of domain A.</param>
    /// <param name="discriminatorB">The discriminator of domain B.</param>
    /// <param name="inputType">Whether the data is images or flat.</param>
    /// <param name="options">
    /// The training settings; the published ones when null. The settings that describe the networks do not apply here.
    /// </param>
    /// <param name="generatorOptimizer">The optimizer of both generators; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The optimizer of both discriminators; Adam with the configured rates when null.</param>
    /// <remarks>
    /// The cycle loss trains both generators at once, so they share one optimizer, as in the authors' implementation.
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when an architecture is null.</exception>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public CycleGAN(
        NeuralNetworkArchitecture<T> generatorAtoB,
        NeuralNetworkArchitecture<T> generatorBtoA,
        NeuralNetworkArchitecture<T> discriminatorA,
        NeuralNetworkArchitecture<T> discriminatorB,
        InputType inputType,
        CycleGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null)
        : base(ImageTranslationNetworks<T>.Combined(generatorAtoB, inputType),
            NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Generative),
            (options ??= new CycleGANOptions()).MaxGradNorm)
    {
        if (generatorBtoA is null) throw new ArgumentNullException(nameof(generatorBtoA));
        if (discriminatorA is null) throw new ArgumentNullException(nameof(discriminatorA));
        if (discriminatorB is null) throw new ArgumentNullException(nameof(discriminatorB));
        options.Validate();
        _options = options;
        Options = _options;

        _generatorAtoB = generatorAtoB;
        _generatorBtoA = generatorBtoA;
        _discriminatorA = discriminatorA;
        _discriminatorB = discriminatorB;
        GeneratorAtoB = ImageTranslationNetworks<T>.Network(generatorAtoB, inputType, options.MaxGradNorm);
        GeneratorBtoA = ImageTranslationNetworks<T>.Network(generatorBtoA, inputType, options.MaxGradNorm);
        DiscriminatorA = ImageTranslationNetworks<T>.Network(discriminatorA, inputType, options.MaxGradNorm);
        DiscriminatorB = ImageTranslationNetworks<T>.Network(discriminatorB, inputType, options.MaxGradNorm);

        _generatorOptimizer = generatorOptimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            ImageTranslationNetworks<T>.Optimizer(GeneratorAtoB, options));
        _discriminatorOptimizer = discriminatorOptimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            ImageTranslationNetworks<T>.Optimizer(DiscriminatorA, options));

        var random = options.Seed is { } seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        _generatedA = new GeneratedImagePool<T>(options.PoolSize, random);
        _generatedB = new GeneratedImagePool<T>(options.PoolSize, random);

        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> PublishedGenerator(CycleGANOptions options, int inputChannels, int outputChannels,
        string component)
    {
        options.Validate();
        if (options.IdentityWeight > 0.0 && inputChannels != outputChannels)
            throw new ArgumentException(
                $"The identity loss compares images of both domains, which have {inputChannels} and {outputChannels} channels. "
                + "Set IdentityWeight to 0 or use the same number of channels.", nameof(options));
        return ImageTranslationNetworks<T>.Generator(options, inputChannels, outputChannels, component);
    }

    /// <summary>Takes one training step on a batch of images from each domain.</summary>
    /// <param name="realA">Images of domain A, [batch, channels, height, width].</param>
    /// <param name="realB">Images of domain B. They need not match those of domain A.</param>
    /// <returns>
    /// The sum of the discriminators' losses, the generators' joint loss, and the unweighted sum of both cycle errors before
    /// the step.
    /// </returns>
    /// <remarks>The cycle error costs two extra passes through the generators; <c>Train</c> does without them.</remarks>
    /// <exception cref="ArgumentNullException">Thrown when an argument is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the batches are empty or differ in size.</exception>
    public (T discLoss, T genLoss, T cycleLoss) TrainStep(Tensor<T> realA, Tensor<T> realB)
    {
        if (realA is null) throw new ArgumentNullException(nameof(realA));
        if (realB is null) throw new ArgumentNullException(nameof(realB));
        if (realA.Shape[0] <= 0) throw new ArgumentException("The batch is empty.", nameof(realA));
        if (realB.Shape[0] != realA.Shape[0])
            throw new ArgumentException($"Batch size mismatch: {realA.Shape[0]} images of domain A but {realB.Shape[0]} of domain B.", nameof(realB));

        var (a, b) = PreparePair(realA, realB);
        GeneratorAtoB.SetTrainingMode(true);
        GeneratorBtoA.SetTrainingMode(true);
        var cycleLoss = Engine.TensorAdd(
            ImageTranslationNetworks<T>.MeanAbsoluteError(
                GeneratorBtoA.ForwardForTrainingDetached(GeneratorAtoB.ForwardForTrainingDetached(a)), a),
            ImageTranslationNetworks<T>.MeanAbsoluteError(
                GeneratorAtoB.ForwardForTrainingDetached(GeneratorBtoA.ForwardForTrainingDetached(b)), b))[0];
        Train(realA, realB);
        return (_lastDiscriminatorLoss, _lastGeneratorLoss, cycleLoss);
    }

    private (Tensor<T> A, Tensor<T> B) PreparePair(Tensor<T> realA, Tensor<T> realB)
        => (WithBatchAxis(realA, GeneratorAtoB.Architecture.InputType), WithBatchAxis(realB, GeneratorBtoA.Architecture.InputType));

    /// <inheritdoc/>
    /// <remarks>Images get a batch axis when they have none.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (WithBatchAxis(input, GeneratorAtoB.Architecture.InputType),
            target is null ? null : WithBatchAxis(target, GeneratorBtoA.Architecture.InputType));

    /// <inheritdoc/>
    /// <remarks>
    /// The published step (cycle_gan_model.py, optimize_parameters): both generators on their adversarial, cycle and identity
    /// losses, then both discriminators on real images and on images from the pools. The generated images are those of the
    /// generators before their step.
    /// </remarks>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var (a, b) = PreparePair(input, target);
        foreach (var network in new[] { GeneratorAtoB, GeneratorBtoA, DiscriminatorA, DiscriminatorB })
            network.SetTrainingMode(true);
        var shownB = _generatedB.Query(GeneratorAtoB.ForwardForTrainingDetached(a));
        var shownA = _generatedA.Query(GeneratorBtoA.ForwardForTrainingDetached(b));
        return new[]
        {
            new TrainingObjective<T>(
                new[] { a, b, Weight(_options.CycleWeightA), Weight(_options.CycleWeightB),
                    Weight(_options.CycleWeightA * _options.IdentityWeight), Weight(_options.CycleWeightB * _options.IdentityWeight) },
                GeneratorLoss)
            {
                Network = GeneratorAtoB,
                Settings = $"{_options.AdversarialLoss} {_options.IdentityWeight > 0.0}",
                Optimizer = _generatorOptimizer,
                Parameters = () => Both(GeneratorAtoB, GeneratorBtoA),
                OnLoss = loss => { _lastGeneratorLoss = loss; LastLoss = loss; },
            },
            new TrainingObjective<T>(new[] { a, shownA, b, shownB }, data => Engine.TensorAdd(
                DiscriminatorLoss(DiscriminatorA, data[0], data[1]),
                DiscriminatorLoss(DiscriminatorB, data[2], data[3])))
            {
                Network = DiscriminatorA,
                Settings = _options.AdversarialLoss.ToString(),
                Optimizer = _discriminatorOptimizer,
                Parameters = () => Both(DiscriminatorA, DiscriminatorB),
                OnLoss = loss => _lastDiscriminatorLoss = loss,
            },
        };
    }

    private static List<Tensor<T>> Both(NeuralNetworkBase<T> first, NeuralNetworkBase<T> second)
        => first.CollectModelTrainableTensors().Concat(second.CollectModelTrainableTensors()).ToList();

    private static Tensor<T> Weight(double value) => TrainingObjective<T>.Weight(MathHelper.GetNumericOperations<T>().FromDouble(value));

    // The images of both domains, the cycle weights of A and B and the identity weights of A and B.
    private Tensor<T> GeneratorLoss(IReadOnlyList<Tensor<T>> data)
    {
        Tensor<T> a = data[0], b = data[1];
        var fakeB = GeneratorAtoB.ForwardForTraining(a);
        var restoredA = GeneratorBtoA.ForwardForTraining(fakeB);
        var fakeA = GeneratorBtoA.ForwardForTraining(b);
        var restoredB = GeneratorAtoB.ForwardForTraining(fakeA);

        var loss = Engine.TensorAdd(
            Judge(DiscriminatorB, fakeB, targetIsReal: true),
            Judge(DiscriminatorA, fakeA, targetIsReal: true));
        loss = Engine.TensorAdd(loss, Distance(restoredA, a, data[2]));
        loss = Engine.TensorAdd(loss, Distance(restoredB, b, data[3]));
        if (_options.IdentityWeight > 0.0)
        {
            loss = Engine.TensorAdd(loss, Distance(GeneratorAtoB.ForwardForTraining(b), b, data[5]));
            loss = Engine.TensorAdd(loss, Distance(GeneratorBtoA.ForwardForTraining(a), a, data[4]));
        }

        return loss;
    }

    private Tensor<T> Distance(Tensor<T> images, Tensor<T> targets, Tensor<T> weight)
        => TrainingObjective<T>.Scale(ImageTranslationNetworks<T>.MeanAbsoluteError(images, targets), weight);

    private Tensor<T> DiscriminatorLoss(NeuralNetworkBase<T> discriminator, Tensor<T> real, Tensor<T> generated)
        => Engine.TensorMultiplyScalar(
            Engine.TensorAdd(Judge(discriminator, real, targetIsReal: true), Judge(discriminator, generated, targetIsReal: false)),
            NumOps.FromDouble(0.5));

    private Tensor<T> Judge(NeuralNetworkBase<T> discriminator, Tensor<T> images, bool targetIsReal)
        => ImageTranslationNetworks<T>.AdversarialLoss(discriminator, discriminator.ForwardForTraining(images), targetIsReal,
            _options.AdversarialLoss);

    /// <summary>Translates images of domain A to domain B, as <c>Predict</c> does.</summary>
    /// <param name="imageA">The images, with or without a batch axis.</param>
    /// <returns>The translated images.</returns>
    public Tensor<T> TranslateAtoB(Tensor<T> imageA)
        => ImageTranslationNetworks<T>.Translate(GeneratorAtoB, imageA, _options.EvaluationMode);

    /// <summary>Translates images of domain B to domain A.</summary>
    /// <param name="imageB">The images, with or without a batch axis.</param>
    /// <returns>The translated images.</returns>
    public Tensor<T> TranslateBtoA(Tensor<T> imageB)
        => ImageTranslationNetworks<T>.Translate(GeneratorBtoA, imageB, _options.EvaluationMode);

    /// <summary>Clears what both optimizers remember of earlier gradients.</summary>
    public void ResetOptimizerState()
    {
        _generatorOptimizer.Reset();
        _discriminatorOptimizer.Reset();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // The layers live in the four networks.
    }

    /// <summary>Puts the model and its four networks in training or evaluation mode.</summary>
    /// <param name="isTraining">Whether to train.</param>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        GeneratorAtoB.SetTrainingMode(isTraining);
        GeneratorBtoA.SetTrainingMode(isTraining);
        DiscriminatorA.SetTrainingMode(isTraining);
        DiscriminatorB.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => TranslateAtoB(input);

    /// <summary>The translation from domain A to domain B, recorded for training.</summary>
    /// <param name="input">The images of domain A.</param>
    /// <returns>The translated images.</returns>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return GeneratorAtoB.ForwardForTraining(input);
    }

    /// <inheritdoc/>
    /// <remarks>The input is an image of domain A; the networks of domain B read its translation.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var translated = GeneratorAtoB.Predict(input);
        return new Dictionary<string, Tensor<T>>
        {
            ["GeneratorAtoB"] = translated.Clone(),
            ["GeneratorBtoA"] = GeneratorBtoA.Predict(translated).Clone(),
            ["DiscriminatorA"] = DiscriminatorA.Predict(input).Clone(),
            ["DiscriminatorB"] = DiscriminatorB.Predict(translated).Clone(),
        };
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
        => new()
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "GeneratorAtoB_Parameters", GeneratorAtoB.GetParameterCount() },
                { "GeneratorBtoA_Parameters", GeneratorBtoA.GetParameterCount() },
                { "DiscriminatorA_Parameters", DiscriminatorA.GetParameterCount() },
                { "DiscriminatorB_Parameters", DiscriminatorB.GetParameterCount() },
                { "CycleWeightA", _options.CycleWeightA },
                { "CycleWeightB", _options.CycleWeightB },
                { "IdentityWeight", _options.IdentityWeight },
            },
            ModelDataProvider = () => SerializeForMetadata(),
        };
}
