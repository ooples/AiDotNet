using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Pix2Pix GAN for paired image-to-image translation tasks.
/// </summary>
/// <remarks>
/// <para>
/// Pix2Pix is a conditional GAN for paired image-to-image translation:
/// - Uses a U-Net generator with skip connections
/// - Uses a PatchGAN discriminator that classifies image patches
/// - Combines adversarial loss with L1 reconstruction loss
/// - Requires paired training data (input-output pairs)
/// - Works for various tasks: edges to photo, day to night, sketch to image, etc.
/// </para>
/// <para><b>For Beginners:</b> Pix2Pix transforms one type of image to another.
///
/// Key features:
/// - Learns from paired examples (input A becomes output B)
/// - Generator: U-Net architecture preserves spatial information
/// - Discriminator: PatchGAN focuses on local image patches
/// - Loss: Both "looks real" and "matches input"
///
/// Example use cases:
/// - Convert sketches to realistic photos
/// - Colorize black-and-white images
/// - Transform day scenes to night
/// - Semantic labels to photorealistic images
/// - Map to satellite image
///
/// Reference: Isola et al., "Image-to-Image Translation with Conditional
/// Adversarial Networks" (2017)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Paired images, [batch, channels, height, width], scaled to [-1, 1].
/// var sketches = Tensor&lt;float&gt;.CreateRandom(4, 3, 256, 256);
/// var photos = Tensor&lt;float&gt;.CreateRandom(4, 3, 256, 256);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new Pix2Pix&lt;float&gt;(new Pix2PixOptions { L1Lambda = 100 }))
///     .Build(sketches, photos);
/// var translated = result.Predict(sketches);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.StyleTransfer)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Image-to-Image Translation with Conditional Adversarial Networks", "https://arxiv.org/abs/1611.07004", Year = 2017, Authors = "Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.0002, Beta1 = 0.5, Beta2 = 0.999,
                ReferenceBatchSize = 1,
                Source = "Isola et al. 2017, Sec. 3.3: minibatch SGD with the Adam solver at a learning "
                        + "rate of 0.0002 and momentum parameters beta1 0.5 and beta2 0.999, trained for "
                        + "200 epochs at batch size 1. The beta1 of 0.5 is well below the usual 0.9 and "
                        + "is the paper value. Both optimizers are verified against this record "
                        + "rather than built from it: the model builds one for the generator and "
                        + "one for the discriminator, each targeting a sub-model rather than this "
                        + "one, so a factory-built optimizer would carry the wrong parameters.")]
public partial class Pix2Pix<T> : ImageTranslationModelLayoutBase<T>
{
    // Generator then Discriminator are discovered as sub-network members in declaration order, which is also the order
    // they are saved in.
    private readonly Pix2PixOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _generatorOptimizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _discriminatorOptimizer;

    // Under the constructor's parameter names, so that a clone is built with them. Null when the options describe the
    // networks: a clone then builds them from its own options.
    private readonly NeuralNetworkArchitecture<T>? _generatorArchitecture;
    private readonly NeuralNetworkArchitecture<T>? _discriminatorArchitecture;

    /// <summary>Gets the network that translates the source image; a U-Net unless configured otherwise.</summary>
    public NeuralNetworkBase<T> Generator { get; private set; }

    /// <summary>
    /// Gets the network that judges a source image together with its translation; a PatchGAN unless configured otherwise.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> It does not give the whole image one mark. It marks every patch, which makes the
    /// generator care about sharp detail everywhere.</para>
    /// </remarks>
    public NeuralNetworkBase<T> Discriminator { get; private set; }

    /// <summary>Creates the published Pix2Pix model and its default optimizers.</summary>
    public Pix2Pix() : this(null) { }

    /// <summary>Creates the configured networks and their default Adam optimizers.</summary>
    public Pix2Pix(Pix2PixOptions? options) : this(options, null, null) { }

    /// <summary>Creates pix2pix with the networks that <paramref name="options"/> describe.</summary>
    /// <param name="options">The settings; the published ones when null.</param>
    /// <param name="generatorOptimizer">The generator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The discriminator's optimizer; Adam with the configured rates when null.</param>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range or the settings do not fit together.</exception>
    public Pix2Pix(
        Pix2PixOptions? options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer)
        : this(PublishedGenerator(options ??= new Pix2PixOptions()),
            ImageTranslationNetworks<T>.Discriminator(options, options.InputChannels + options.OutputChannels),
            InputType.ThreeDimensional, options, generatorOptimizer, discriminatorOptimizer)
    {
        _generatorArchitecture = null;
        _discriminatorArchitecture = null;
    }

    /// <summary>Creates pix2pix with networks of your own.</summary>
    /// <param name="generatorArchitecture">The generator: source in, translation out.</param>
    /// <param name="discriminatorArchitecture">
    /// The discriminator. Its input is the source and the judged image side by side: as channels for images, as features
    /// for flat data.
    /// </param>
    /// <param name="inputType">Whether the data is images or flat.</param>
    /// <param name="options">
    /// The training settings; the published ones when null. The settings that describe the networks do not apply here.
    /// </param>
    /// <param name="generatorOptimizer">The generator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The discriminator's optimizer; Adam with the configured rates when null.</param>
    /// <exception cref="ArgumentNullException">Thrown when an architecture is null.</exception>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public Pix2Pix(
        NeuralNetworkArchitecture<T> generatorArchitecture,
        NeuralNetworkArchitecture<T> discriminatorArchitecture,
        InputType inputType,
        Pix2PixOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null)
        : base(ImageTranslationNetworks<T>.Combined(generatorArchitecture, inputType),
            NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Generative),
            (options ??= new Pix2PixOptions()).MaxGradNorm)
    {
        if (discriminatorArchitecture is null)
            throw new ArgumentNullException(nameof(discriminatorArchitecture), "The discriminator architecture cannot be null.");
        options.Validate();
        _options = options;
        Options = _options;

        _generatorArchitecture = generatorArchitecture;
        _discriminatorArchitecture = discriminatorArchitecture;
        Generator = ImageTranslationNetworks<T>.Network(generatorArchitecture, inputType, options.MaxGradNorm);
        Discriminator = ImageTranslationNetworks<T>.Network(discriminatorArchitecture, inputType, options.MaxGradNorm);
        _generatorOptimizer = generatorOptimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            ImageTranslationNetworks<T>.Optimizer(Generator, options));
        _discriminatorOptimizer = discriminatorOptimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            ImageTranslationNetworks<T>.Optimizer(Discriminator, options));

        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> PublishedGenerator(Pix2PixOptions options)
    {
        options.Validate();
        return ImageTranslationNetworks<T>.Generator(options, options.InputChannels, options.OutputChannels);
    }

    /// <summary>Takes one training step on a batch of image pairs.</summary>
    /// <param name="inputImages">The source images, [batch, channels, height, width].</param>
    /// <param name="targetImages">The image each source should become.</param>
    /// <returns>The discriminator's loss, the generator's loss and the unweighted L1 distance to the targets.</returns>
    /// <exception cref="ArgumentNullException">Thrown when an argument is null.</exception>
    public (T discriminatorLoss, T generatorLoss, T l1Loss) TrainStep(Tensor<T> inputImages, Tensor<T> targetImages)
    {
        if (inputImages is null) throw new ArgumentNullException(nameof(inputImages));
        if (targetImages is null) throw new ArgumentNullException(nameof(targetImages));
        Train(inputImages, targetImages);
        return (_lastDiscriminatorLoss, _lastGeneratorLoss, _lastL1Loss);
    }

    private T _lastDiscriminatorLoss = MathHelper.GetNumericOperations<T>().Zero;
    private T _lastGeneratorLoss = MathHelper.GetNumericOperations<T>().Zero;
    private T _lastL1Loss = MathHelper.GetNumericOperations<T>().Zero;

    /// <inheritdoc/>
    /// <remarks>Source and target images get a batch axis when they have none.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (WithBatchAxis(input, Generator.Architecture.InputType),
            target is null ? null : WithBatchAxis(target, Generator.Architecture.InputType));

    /// <inheritdoc/>
    /// <remarks>
    /// The published step (pix2pix_model.py, optimize_parameters): the discriminator on half the sum of its losses for the
    /// generated and the real pairs, then the generator on the updated discriminator's verdict plus the weighted L1
    /// distance. The discriminator stays in training mode while it judges for the generator.
    /// </remarks>
    /// <inheritdoc />
    // DefineTrainingObjectives runs Generator.ForwardForTrainingDetached (which advances UNet decoder dropout RNG)
    // outside the objective closures before compiled tape capture.
    private protected override bool HostPreprocessesTrainingInput => true;

    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var (source, preparedTarget) = PrepareTrainingPair(input, target, 0);
        var wanted = preparedTarget ?? target;
        Generator.SetTrainingMode(true);
        Discriminator.SetTrainingMode(true);
        var generated = Generator.ForwardForTrainingDetached(source);
        _lastL1Loss = ImageTranslationNetworks<T>.MeanAbsoluteError(generated, wanted)[0];
        return new[]
        {
            new TrainingObjective<T>(
                new[] { source, wanted, generated },
                data => Engine.TensorMultiplyScalar(
                    Engine.TensorAdd(
                        Judge(Pair(data[0], data[2]), targetIsReal: false),
                        Judge(Pair(data[0], data[1]), targetIsReal: true)),
                    NumOps.FromDouble(0.5)))
            {
                Network = Discriminator,
                Settings = _options.AdversarialLoss.ToString(),
                Optimizer = _discriminatorOptimizer,
                OnLoss = loss => _lastDiscriminatorLoss = loss,
            },
            new TrainingObjective<T>(
                new[] { source, wanted, TrainingObjective<T>.Weight(NumOps.FromDouble(_options.L1Lambda)) },
                data =>
                {
                    var translated = Generator.ForwardForTraining(data[0]);
                    return Engine.TensorAdd(
                        Judge(Pair(data[0], translated), targetIsReal: true),
                        TrainingObjective<T>.Scale(ImageTranslationNetworks<T>.MeanAbsoluteError(translated, data[1]), data[2]));
                })
            {
                Network = Generator,
                Settings = _options.AdversarialLoss.ToString(),
                Optimizer = _generatorOptimizer,
                OnLoss = loss => { _lastGeneratorLoss = loss; LastLoss = loss; },
            },
        };
    }

    private Tensor<T> Judge(Tensor<T> pairs, bool targetIsReal)
        => ImageTranslationNetworks<T>.AdversarialLoss(Discriminator, Discriminator.ForwardForTraining(pairs), targetIsReal,
            _options.AdversarialLoss);

    /// <summary>Translates images.</summary>
    /// <param name="inputImages">The source images, with or without a batch axis.</param>
    /// <returns>The translated images.</returns>
    /// <remarks>See <see cref="ImageTranslationGanOptions.EvaluationMode"/> for when two calls give the same picture.</remarks>
    public Tensor<T> Translate(Tensor<T> inputImages) => Predict(inputImages);

    /// <summary>
    /// The source next to the judged image, along the channels of images and the features of flat data (Isola et al. 2017,
    /// equation 1).
    /// </summary>
    private Tensor<T> Pair(Tensor<T> source, Tensor<T> judged)
    {
        int batch = source.Shape[0];
        if (judged.Shape[0] != batch)
            throw new ArgumentException($"There are {batch} source images but {judged.Shape[0]} images to judge.");
        if (source.Rank == judged.Rank && source.Rank >= 2)
            return Engine.TensorConcatenate(new[] { source, judged }, axis: 1);
        return Engine.TensorConcatenate(new[]
        {
            Engine.Reshape(source, new[] { batch, source.Length / batch }),
            Engine.Reshape(judged, new[] { batch, judged.Length / batch }),
        }, axis: 1);
    }

    /// <summary>Clears what both optimizers remember of earlier gradients.</summary>
    public void ResetOptimizerState()
    {
        _generatorOptimizer.Reset();
        _discriminatorOptimizer.Reset();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // The layers live in the generator and the discriminator.
    }

    /// <inheritdoc/>
    /// <remarks>The discriminator is read the way it is trained: on the source image and its translation.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var result = new Dictionary<string, Tensor<T>>();
        foreach (var activation in Generator.GetNamedLayerActivations(input))
            result["Generator/" + activation.Key] = activation.Value;
        var source = WithBatchAxis(input, Generator.Architecture.InputType);
        var translated = WithBatchAxis(Generator.Predict(input), Generator.Architecture.InputType);
        foreach (var activation in Discriminator.GetNamedLayerActivations(Pair(source, translated)))
            result["Discriminator/" + activation.Key] = activation.Value;
        return result;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => ImageTranslationNetworks<T>.Translate(Generator, input, _options.EvaluationMode);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
        => new()
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "GeneratorParameters", Generator.GetParameterCount() },
                { "DiscriminatorParameters", Discriminator.GetParameterCount() },
                { "L1Lambda", _options.L1Lambda },
            },
            ModelDataProvider = () => SerializeForMetadata(),
        };
}
