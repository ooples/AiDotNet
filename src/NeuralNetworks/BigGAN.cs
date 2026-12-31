using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// BigGAN (Brock et al. 2019): a class-conditional GAN of residual networks with spectral normalization, self-attention and
/// noise that enters at every resolution.
/// </summary>
/// <remarks>
/// <para>
/// The networks, their starting weights and the training step follow the authors' PyTorch code (BigGAN-PyTorch). The
/// generator reads rows of noise followed by a one-hot class; the discriminator scores an image together with its class.
/// Images are generated with an average of the generator's weights over the training steps.
/// </para>
/// <para><b>Reference:</b> Brock, Donahue and Simonyan, <i>Large Scale GAN Training for High Fidelity Natural
/// Image Synthesis</i>, ICLR 2019. <see href="https://arxiv.org/abs/1809.11096">Paper</see>.</para>
/// <para><b>For Beginners:</b> You tell BigGAN which kind of picture you want, such as "cat" or "dog", and it invents one.
/// Train it with pictures and their classes through <see cref="TrainStep(Tensor{T}, Tensor{T}, Tensor{T}, Tensor{T})"/>, or
/// give the builder rows made by <see cref="JoinNoiseAndClasses"/> as the inputs and the pictures as the targets.</para>
/// </remarks>
/// <example>
/// <code>
/// var model = new BigGAN&lt;float&gt;(new BigGANOptions
/// {
///     NumClasses = 10, ImageHeight = 32, ImageWidth = 32, LatentSize = 128, GeneratorChannels = 64, DiscriminatorChannels = 64,
/// });
/// // Real images in [-1, 1] of class 3, and as many rows of noise with that class.
/// var images = Tensor&lt;float&gt;.CreateRandom(16, 3, 32, 32);
/// var inputs = model.JoinNoiseAndClasses(model.GenerateRandomNoiseTensor(16, 128), model.CreateOneHotLabels(16, 3));
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(model)
///     .Build(inputs, images);
/// var generated = result.Predict(inputs);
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
    private readonly ILossFunction<T>? _lossFunction;
    private readonly int _imageHeight;
    private readonly int _imageWidth;
    private int _generatorSteps;

    /// <summary>
    /// Gets the network that holds the average of the generator's weights and generates the images, or null when
    /// <see cref="BigGANOptions.AverageDecay"/> is 0.
    /// </summary>
    public NeuralNetworkBase<T>? AveragedGenerator { get; private set; }

    /// <summary>Gets the length of the noise.</summary>
    public int LatentSize { get; }

    /// <summary>Gets the number of classes.</summary>
    public int NumClasses { get; }

    /// <summary>
    /// Gets or sets whether noise values further from 0 than <see cref="TruncationThreshold"/> are drawn again when the model
    /// draws the noise. Starts with <see cref="BigGANOptions.UseTruncation"/>.
    /// </summary>
    public bool UseTruncation { get; set; }

    /// <summary>
    /// Gets or sets the largest noise value of the truncation trick (Brock et al. 2019, section 3.1). Starts with
    /// <see cref="BigGANOptions.TruncationThreshold"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller value gives better-looking but more similar pictures.</para>
    /// </remarks>
    public double TruncationThreshold { get; set; }

    /// <summary>Creates a BigGAN.</summary>
    /// <param name="options">The settings; those of the authors' 128x128 ImageNet model when null.</param>
    /// <param name="generatorOptimizer">The generator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The discriminator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="lossFunction">
    /// The loss of the discriminator's scores against 1 for real and 0 for generated images; the hinge loss when null. The
    /// scores are logits.
    /// </param>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range or the settings do not fit together.</exception>
    public BigGAN(
        BigGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(GeneratorArchitecture(options ??= new BigGANOptions()),
            DiscriminatorArchitecture(options),
            InputType.ThreeDimensional,
            generatorOptimizer,
            discriminatorOptimizer,
            lossFunction,
            new GenerativeAdversarialNetworkOptions { MaxGradNorm = options.MaxGradNorm, DiscriminatorSteps = options.CriticIterations, Seed = options.Seed },
            OptimizerOptions(options, options.InitialLearningRate),
            OptimizerOptions(options, options.DiscriminatorLearningRate))
    {
        _options = options;
        LatentSize = options.LatentSize;
        NumClasses = options.NumClasses;
        _imageHeight = options.ImageHeight;
        _imageWidth = options.ImageWidth;
        Options = _options;
        _lossFunction = lossFunction;
        UseTruncation = options.UseTruncation;
        TruncationThreshold = options.TruncationThreshold;
        if (options.AverageDecay > 0.0)
        {
            // GeneratorAverage.Create immediately copies every weight from Generator, so avoid
            // running expensive O(N*C) orthogonal initialization a second time just to discard it.
            var avgOptions = options.Initialization == ImageTranslationInitialization.Orthogonal
                ? new BigGANOptions
                {
                    LatentSize = options.LatentSize,
                    NumClasses = options.NumClasses,
                    ClassEmbeddingDim = options.ClassEmbeddingDim,
                    ImageChannels = options.ImageChannels,
                    ImageHeight = options.ImageHeight,
                    ImageWidth = options.ImageWidth,
                    GeneratorChannels = options.GeneratorChannels,
                    DiscriminatorChannels = options.DiscriminatorChannels,
                    UseSelfAttention = options.UseSelfAttention,
                    AttentionResolutions = options.AttentionResolutions,
                    UseHierarchicalLatent = options.UseHierarchicalLatent,
                    UseSpectralNormalization = options.UseSpectralNormalization,
                    PowerIterations = options.PowerIterations,
                    SpectralEpsilon = options.SpectralEpsilon,
                    NormalizationEpsilon = options.NormalizationEpsilon,
                    Initialization = ImageTranslationInitialization.Normal,
                    Seed = options.Seed,
                }
                : options;
            AveragedGenerator = GeneratorAverage<T>.Create(GeneratorArchitecture(avgOptions), Generator);
        }

        // The same bodies accept plain noise and noise with a one-hot class appended.
        int[] conditionalShape = [LatentSize + NumClasses];
        if (Generator is FeedForwardNeuralNetwork<T> generator) generator.AcceptAdditionalInputShape(conditionalShape);
        if (AveragedGenerator is FeedForwardNeuralNetwork<T> average) average.AcceptAdditionalInputShape(conditionalShape);
    }

    private static AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> OptimizerOptions(BigGANOptions options, double rate)
    {
        var adam = CreateAdamOptimizerOptions(rate, options.Beta1, options.Beta2);
        adam.Epsilon = options.AdamEpsilon;
        adam.UseAdaptiveBetas = false;
        return adam;
    }

    private static int[] AttentionResolutions(BigGANOptions options) => options.UseSelfAttention ? options.AttentionResolutions : Array.Empty<int>();

    private static int PowerIterations(BigGANOptions options) => options.UseSpectralNormalization ? options.PowerIterations : 0;

    private static NeuralNetworkArchitecture<T> GeneratorArchitecture(BigGANOptions options)
        => GanArchitectureSeed.Build(options.Seed, "generator", () => CreateGeneratorArchitecture(options));

    private static NeuralNetworkArchitecture<T> CreateGeneratorArchitecture(BigGANOptions options)
    {
        options.Validate();
        var body = new BigGanGeneratorBody<T>(options.LatentSize, options.NumClasses, options.ClassEmbeddingDim, options.ImageChannels,
            options.ImageHeight, options.ImageWidth, options.GeneratorChannels, AttentionResolutions(options),
            options.UseHierarchicalLatent, PowerIterations(options), options.SpectralEpsilon, options.NormalizationEpsilon, options.Initialization);
        return new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Medium,
            inputSize: options.LatentSize, outputSize: options.ImageChannels * options.ImageHeight * options.ImageWidth,
            layers: new List<ILayer<T>> { body });
    }

    private static NeuralNetworkArchitecture<T> DiscriminatorArchitecture(BigGANOptions options)
        => GanArchitectureSeed.Build(options.Seed, "discriminator", () => CreateDiscriminatorArchitecture(options));

    private static NeuralNetworkArchitecture<T> CreateDiscriminatorArchitecture(BigGANOptions options)
    {
        var body = new BigGanDiscriminatorBody<T>(options.ImageChannels, options.ImageHeight, options.ImageWidth,
            options.DiscriminatorChannels, options.NumClasses, AttentionResolutions(options), options.UseWideDiscriminator,
            PowerIterations(options), options.SpectralEpsilon, options.Initialization);
        return new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Medium, inputDepth: options.ImageChannels, inputHeight: options.ImageHeight, inputWidth: options.ImageWidth,
            outputSize: 1, layers: new List<ILayer<T>> { body });
    }

    private BigGanDiscriminatorBody<T> DiscriminatorBody => (BigGanDiscriminatorBody<T>)Discriminator.Layers[0];

    internal override int FeatureLayerCount => DiscriminatorBody.BlockCount;

    internal override (Tensor<T> Scores, List<Tensor<T>> Features) DiscriminatorFeatures(Tensor<T> images, int[] layers)
    {
        var maps = new List<Tensor<T>>();
        var scores = DiscriminatorBody.Score(images, null, maps);
        return (scores, maps.Where((_, block) => Array.IndexOf(layers, block) >= 0).ToList());
    }

    /// <summary>Draws standard normal noise, truncated when <see cref="UseTruncation"/> is on.</summary>
    /// <param name="batchSize">The number of rows.</param>
    /// <param name="noiseSize">The length of a row; the model's latent size.</param>
    /// <returns>The noise, [batchSize, noiseSize].</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a size is not positive.</exception>
    public override Tensor<T> GenerateRandomNoiseTensor(int batchSize, int noiseSize)
        => UseTruncation ? TruncatedNoise(batchSize, noiseSize) : base.GenerateRandomNoiseTensor(batchSize, noiseSize);

    // Values beyond the threshold are drawn again. Below 1 that would reject most draws, so uniform values are accepted in
    // proportion to the normal density instead, which gives the same distribution.
    private Tensor<T> TruncatedNoise(int batchSize, int noiseSize)
    {
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");
        if (noiseSize <= 0) throw new ArgumentOutOfRangeException(nameof(noiseSize), noiseSize, "Noise size must be positive.");
        double threshold = TruncationThreshold;
        if (!(threshold > 0.0)) throw new InvalidOperationException($"TruncationThreshold must be positive; got {threshold}.");
        var noise = new Tensor<T>([batchSize, noiseSize]);
        var random = Random;
        ConversionsHelper.FillFromSamples(noise.AsWritableSpan(), () =>
        {
            while (true)
            {
                double value = threshold < 1.0 ? (2.0 * random.NextDouble() - 1.0) * threshold : random.NextGaussian();
                bool accepted = threshold < 1.0 ? random.NextDouble() < Math.Exp(-0.5 * value * value) : Math.Abs(value) <= threshold;
                if (accepted) return value;
            }
        });
        return noise;
    }

    /// <summary>Joins rows of noise and one-hot classes into the generator's input.</summary>
    /// <param name="noise">The noise, [batch, <see cref="LatentSize"/>].</param>
    /// <param name="classLabels">The one-hot classes, [batch, <see cref="NumClasses"/>].</param>
    /// <returns>The rows, [batch, LatentSize + NumClasses].</returns>
    /// <exception cref="ArgumentException">Thrown when a shape does not fit.</exception>
    public Tensor<T> JoinNoiseAndClasses(Tensor<T> noise, Tensor<T> classLabels)
    {
        Guard.NotNull(noise);
        if (noise.Rank != 2 || noise.Shape[1] != LatentSize)
            throw new ArgumentException($"noise must be [batch, {LatentSize}]; got [{string.Join(", ", noise._shape)}].", nameof(noise));
        ValidateLabels(classLabels, noise.Shape[0], nameof(classLabels));
        return Engine.TensorConcatenate(new[] { noise, classLabels }, axis: 1);
    }

    /// <summary>Generates an image of the given class from every row of noise.</summary>
    /// <param name="noise">The noise, [batch, <see cref="LatentSize"/>].</param>
    /// <param name="classLabels">The one-hot classes, [batch, <see cref="NumClasses"/>].</param>
    /// <returns>The images, in [-1, 1].</returns>
    /// <exception cref="ArgumentException">Thrown when a shape does not fit.</exception>
    public Tensor<T> GenerateConditional(Tensor<T> noise, Tensor<T> classLabels) => Predict(JoinNoiseAndClasses(noise, classLabels));

    /// <summary>Scores how real images look for their classes.</summary>
    /// <param name="images">The images.</param>
    /// <param name="classLabels">The one-hot classes, [batch, <see cref="NumClasses"/>].</param>
    /// <returns>One logit per image.</returns>
    /// <exception cref="ArgumentException">Thrown when a shape does not fit.</exception>
    public Tensor<T> DiscriminateConditional(Tensor<T> images, Tensor<T> classLabels)
    {
        Guard.NotNull(images);
        ValidateLabels(classLabels, images.Rank == 3 ? 1 : images.Shape[0], nameof(classLabels));
        Discriminator.SetTrainingMode(false);
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return DiscriminatorBody.Forward(images, classLabels);
    }

    /// <summary>Makes rows that all name one class.</summary>
    /// <param name="batchSize">The number of rows.</param>
    /// <param name="classIndex">The class, from 0.</param>
    /// <returns>The one-hot rows, [batchSize, <see cref="NumClasses"/>].</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when an argument is out of its range.</exception>
    public Tensor<T> CreateOneHotLabels(int batchSize, int classIndex)
    {
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");
        if (classIndex < 0 || classIndex >= NumClasses)
            throw new ArgumentOutOfRangeException(nameof(classIndex), classIndex,
                $"Class index must be between 0 and {NumClasses - 1} (inclusive).");
        var classIndices = new Tensor<int>([batchSize]);
        classIndices.Fill(classIndex);
        return Engine.TensorOneHot<T>(classIndices, NumClasses);
    }

    /// <summary>Runs one training iteration on images with their classes.</summary>
    /// <param name="realImages">The real images.</param>
    /// <param name="realLabels">Their one-hot classes.</param>
    /// <param name="noise">As many rows of noise.</param>
    /// <param name="fakeLabels">The one-hot classes to generate.</param>
    /// <returns>The losses of the last discriminator step and of the generator step, each before its update.</returns>
    /// <exception cref="ArgumentException">Thrown when a shape does not fit.</exception>
    public (T discriminatorLoss, T generatorLoss) TrainStep(Tensor<T> realImages, Tensor<T> realLabels, Tensor<T> noise, Tensor<T> fakeLabels)
    {
        Guard.NotNull(realImages);
        ValidateLabels(realLabels, realImages.Shape[0], nameof(realLabels));
        _pendingRealLabels = realLabels;
        try
        {
            return TrainStep(realImages, JoinNoiseAndClasses(noise, fakeLabels));
        }
        finally
        {
            _pendingRealLabels = null;
        }
    }

    [Scratch]
    private Tensor<T>? _pendingRealLabels;

    private void ValidateLabels(Tensor<T> labels, int batchSize, string name)
    {
        Guard.NotNull(labels, name);
        if (labels.Rank != 2 || labels.Shape[0] != batchSize || labels.Shape[1] != NumClasses)
            throw new ArgumentException(
                $"{name} must be one-hot [{batchSize}, {NumClasses}]; got [{string.Join(", ", labels._shape)}].", name);
    }

    /// <summary>Runs the authors' training step: the discriminator steps, the generator step and the weight average.</summary>
    /// <param name="input">Rows of noise, each followed by its one-hot class; without a class the images count as unlabelled.</param>
    /// <param name="expectedOutput">As many real images, of the classes in <paramref name="input"/>.</param>
    /// <returns>Always true: the iteration is this model's training step.</returns>
    /// <exception cref="ArgumentException">Thrown when a shape does not fit.</exception>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        var rows = WithBatchAxis(input, InputType.OneDimensional);
        var realImages = WithBatchAxis(expectedOutput, InputType.ThreeDimensional);
        int batch = rows.Shape[0];
        if (rows.Shape[1] != LatentSize && rows.Shape[1] != LatentSize + NumClasses)
            throw new ArgumentException(
                $"The input must be [batch, {LatentSize}] or [batch, {LatentSize + NumClasses}]; got [{string.Join(", ", rows._shape)}].", nameof(input));
        if (realImages.Shape[0] != batch)
            throw new ArgumentException($"Got {batch} rows of noise and {realImages.Shape[0]} images; they must be as many.", nameof(expectedOutput));

        // Classes of zeros leave the class out of the generator and the score.
        var fakeLabels = rows.Shape[1] == LatentSize ? new Tensor<T>([batch, NumClasses]) : Engine.TensorNarrow(rows, 1, LatentSize, NumClasses);
        if (rows.Shape[1] == LatentSize) rows = Engine.TensorConcatenate(new[] { rows, fakeLabels }, 1);
        var realLabels = _pendingRealLabels ?? fakeLabels;

        Generator.SetTrainingMode(true);
        Discriminator.SetTrainingMode(true);
        T discriminatorLoss = NumOps.Zero;
        for (int step = 0; step < _options.CriticIterations; step++)
        {
            var stepRows = step == 0 ? rows : JoinNoiseAndClasses(base.GenerateRandomNoiseTensor(batch, LatentSize), fakeLabels);
            discriminatorLoss = StepDiscriminator(realImages, realLabels, stepRows, fakeLabels);
        }

        T generatorLoss = StepGenerator(realImages, rows);
        RecordLosses(discriminatorLoss, generatorLoss);
        _generatorSteps++;
        if (AveragedGenerator is { } average)
            GeneratorAverage<T>.Update(average, Generator, _generatorSteps < _options.AverageStart ? 0.0 : _options.AverageDecay);
        return true;
    }

    private T StepDiscriminator(Tensor<T> realImages, Tensor<T> realLabels, Tensor<T> rows, Tensor<T> fakeLabels)
    {
        int batch = realImages.Shape[0];
        // A training pass like any other, except that nothing is recorded: as in the authors' code it advances the
        // generator's running statistics and singular vectors.
        Tensor<T> fakeImages;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            fakeImages = Engine.StopGradient(Generator.ForwardForTraining(rows));
        RememberBatch(realImages, fakeImages);
        var images = Engine.TensorConcatenate(new[] { fakeImages, realImages }, 0);
        var labels = Engine.TensorConcatenate(new[] { fakeLabels, realLabels }, 0);
        int[] imageShape = images._shape, labelShape = labels._shape;
        var body = DiscriminatorBody;
        return Step(Discriminator, StepInputPacking<T>.Pack(images, labels, PenaltyWeight(_options.DiscriminatorOrthogonalPenalty)), data =>
        {
            var both = StepInputPacking<T>.Slice(data, 0, imageShape);
            var classes = StepInputPacking<T>.Slice(data, images.Length, labelShape);
            var fake = Engine.TensorNarrow(both, 0, 0, batch);
            var real = Engine.TensorNarrow(both, 0, batch, batch);
            Tensor<T> fakeScores, realScores;
            if (_options.SplitDiscriminatorBatch)
            {
                fakeScores = body.Forward(fake, Engine.TensorNarrow(classes, 0, 0, batch));
                realScores = body.Forward(real, Engine.TensorNarrow(classes, 0, batch, batch));
            }
            else
            {
                var scores = body.Forward(both, classes);
                fakeScores = Engine.TensorNarrow(scores, 0, 0, batch);
                realScores = Engine.TensorNarrow(scores, 0, batch, batch);
            }

            var loss = _lossFunction is null
                ? Engine.TensorAdd(Mean(Hinge(Engine.TensorNegate(realScores))), Mean(Hinge(fakeScores)))
                : Engine.TensorAdd(AdversarialLoss(realScores, targetIsReal: true), AdversarialLoss(fakeScores, targetIsReal: false));
            loss = WithOrthogonalPenalty(loss, Discriminator, _options.DiscriminatorOrthogonalPenalty > 0.0,
                StepInputPacking<T>.Slice(data, images.Length + labels.Length, [1]));
            var realClasses = Engine.TensorNarrow(classes, 0, batch, batch);
            return WithGradientPenalty(loss, real, fake, points => body.Forward(points, realClasses));
        });
    }

    private T StepGenerator(Tensor<T> realImages, Tensor<T> rows)
    {
        bool matchFeatures = MatchesFeatures;
        int[] rowShape = rows._shape, imageShape = realImages._shape;
        var body = DiscriminatorBody;
        var penalty = PenaltyWeight(_options.GeneratorOrthogonalPenalty);
        var packed = matchFeatures
            ? StepInputPacking<T>.Pack(rows, penalty, realImages, FeatureMatchingScale())
            : StepInputPacking<T>.Pack(rows, penalty);
        return Step(Generator, packed, data =>
        {
            var latent = StepInputPacking<T>.Slice(data, 0, rowShape);
            var maps = new List<Tensor<T>>();
            var generated = Generator.ForwardForTraining(latent);
            var scores = body.Score(generated, Engine.TensorNarrow(latent, 1, LatentSize, NumClasses), matchFeatures ? maps : null);
            var loss = _lossFunction is null ? Engine.TensorNegate(Mean(scores)) : AdversarialLoss(scores, targetIsReal: true);
            loss = WithOrthogonalPenalty(loss, Generator, _options.GeneratorOrthogonalPenalty > 0.0, StepInputPacking<T>.Slice(data, rows.Length, [1]));
            if (!matchFeatures) return loss;
            var layers = FeatureLayers();
            return WithFeatureMatching(loss, StepInputPacking<T>.Slice(data, rows.Length + 1, imageShape),
                maps.Where((_, block) => Array.IndexOf(layers, block) >= 0).ToList(),
                StepInputPacking<T>.Slice(data, rows.Length + 1 + realImages.Length, [1]));
        });
    }

    private Tensor<T> Hinge(Tensor<T> margin) => Engine.ReLU(Engine.TensorAddScalar(margin, NumOps.One));

    private Tensor<T> Mean(Tensor<T> values) => Engine.ReduceMean(values, Enumerable.Range(0, values.Rank).ToArray(), keepDims: false);

    // Section 3.1, equation 3: the squared products of different rows of a weight. The authors' code adds the gradient
    // 2 (W W^T * (1 - I)) W, which is that of half their sum.
    private Tensor<T> WithOrthogonalPenalty(Tensor<T> loss, NeuralNetworkBase<T> network, bool penalize, Tensor<T> weightOfPenalty)
    {
        if (!penalize) return loss;
        foreach (var weight in SpectralMaps(network.Layers[0]).Select(map => map.Weights))
        {
            int rows = weight.Shape[0];
            var matrix = Engine.Reshape(weight, [rows, weight.Length / rows]);
            var products = Engine.TensorMatMul(matrix, Engine.TensorTranspose(matrix));
            var others = Engine.TensorMultiply(products, Engine.TensorSubtract(Ones(rows), Engine.TensorEye<T>(rows)));
            loss = Engine.TensorAdd(loss, TrainingObjective<T>.Scale(
                Engine.ReduceSum(Engine.TensorMultiply(others, others), [0, 1], keepDims: false), weightOfPenalty));
        }

        return loss;
    }

    private Tensor<T> PenaltyWeight(double strength) => TrainingObjective<T>.Weight(NumOps.FromDouble(0.5 * strength));

    private Tensor<T> Ones(int size)
    {
        var ones = new Tensor<T>([size, size]);
        Engine.TensorFill(ones, NumOps.One);
        return ones;
    }

    // Every normalized weight. The class embedding is left out, as in the authors' code.
    private static IEnumerable<SpectralMapLayer<T>> SpectralMaps(ILayer<T> layer)
        => layer is SpectralMapLayer<T> map
            ? new[] { map }
            : layer.GetSubLayers().Where(part => layer is not BigGanGeneratorBody<T> body || !ReferenceEquals(part, body.ClassEmbedding)).SelectMany(SpectralMaps);

    private T Step(NeuralNetworkBase<T> network, Tensor<T> data, Func<Tensor<T>, Tensor<T>> loss)
        => TrainAdversarialStep(network, data, loss,
            $"{_options.SplitDiscriminatorBatch} {_options.DiscriminatorOrthogonalPenalty > 0.0} {_options.GeneratorOrthogonalPenalty > 0.0}");

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => ImageTranslationNetworks<T>.Translate(AveragedGenerator ?? Generator, WithBatchAxis(input, InputType.OneDimensional), _options.EvaluationMode);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "BigGAN";
        metadata.SetProperty("ModelType", "BigGAN");
        metadata.SetProperty("LatentSize", LatentSize);
        metadata.SetProperty("NumClasses", NumClasses);
        metadata.SetProperty("ImageHeight", _imageHeight);
        metadata.SetProperty("ImageWidth", _imageWidth);
        return metadata;
    }
}
