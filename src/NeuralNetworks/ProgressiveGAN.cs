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
/// The progressive GAN (Karras et al. 2018): it learns 4x4 images first and grows both networks, one doubling at a time, to
/// the final size.
/// </summary>
/// <remarks>
/// <para>
/// Written from the paper: equalized learning rates, pixelwise feature normalization, the minibatch standard deviation, the
/// Wasserstein loss with gradient penalty and drift term, new layers that fade in, and images from an average of the
/// generator's weights. Training images always have the final size and are shrunk to the size the networks have grown to;
/// generated images have the final size too, enlarged by repeating pixels until the networks are fully grown.
/// </para>
/// <para>
/// By default the networks grow with the number of training images seen: 800,000 per new size to fade it in and 800,000 to
/// settle. For a small data set lower <see cref="ProgressiveGANOptions.FadeImages"/> and
/// <see cref="ProgressiveGANOptions.StabilizationImages"/>, or training ends at a small size.
/// </para>
/// <para><b>For Beginners:</b> Painting a large picture is easier when you first block in the rough shapes and add detail
/// later. This model learns in the same order.</para>
/// </remarks>
/// <example>
/// <code>
/// // 32x32 images: 4 * 2^3.
/// var model = new ProgressiveGAN&lt;float&gt;(new ProgressiveGANOptions
/// {
///     MaxResolutionLevel = 3, LatentSize = 64, GeneratorChannels = 64, DiscriminatorChannels = 64, FadeImages = 5000, StabilizationImages = 5000,
/// });
/// // Real images in [-1, 1], and as many rows of noise.
/// var images = Tensor&lt;float&gt;.CreateRandom(16, 3, 32, 32);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(model)
///     .Build(model.GenerateRandomNoiseTensor(16, 64), images);
/// var generated = result.Predict(model.GenerateRandomNoiseTensor(4, 64));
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
[ResearchPaper("Progressive Growing of GANs for Improved Quality, Stability, and Variation", "https://arxiv.org/abs/1710.10196", Year = 2018, Authors = "Tero Karras, Timo Aila, Samuli Laine, Jaakko Lehtinen")]
public partial class ProgressiveGAN<T> : GenerativeAdversarialNetwork<T>
{
    private readonly ProgressiveGANOptions _options;
    private readonly ILossFunction<T>? _lossFunction;
    private double _alpha = 1.0;

    // The fade-in of the step being recorded, so that a compiled step reads it from its data.
    [Scratch]
    private Tensor<T>? _stepAlpha;

    /// <summary>
    /// Gets the network that holds the average of the generator's weights and generates the images, or null when
    /// <see cref="ProgressiveGANOptions.AverageDecay"/> is 0.
    /// </summary>
    public NeuralNetworkBase<T>? AveragedGenerator { get; private set; }

    /// <summary>Gets the length of the noise.</summary>
    public int LatentSize => _options.LatentSize;

    /// <summary>Gets the level of the final images, which have 4 * 2^level pixels a side.</summary>
    public int MaxResolutionLevel => _options.MaxResolutionLevel;

    /// <summary>Gets the level the networks have grown to.</summary>
    public int CurrentResolutionLevel { get; private set; }

    /// <summary>Gets how many real images the model has trained on, which decides when it grows.</summary>
    public long ImagesShown { get; private set; }

    /// <summary>Gets or sets how far the current level has faded in, from 0 (not at all) to 1.</summary>
    /// <exception cref="InvalidOperationException">Thrown when set while the model grows by itself.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when set to a value outside 0 to 1.</exception>
    [Scratch] // _alpha holds the value; restoring must not go through the setter.
    public double Alpha
    {
        get => _alpha;
        set
        {
            if (_options.AutomaticGrowth)
                throw new InvalidOperationException("The model fades new layers in by itself; set ProgressiveGANOptions.AutomaticGrowth to false to do it yourself.");
            if (!(value is >= 0.0 and <= 1.0)) throw new ArgumentOutOfRangeException(nameof(value), value, "Alpha must be from 0 to 1.");
            _alpha = value;
            SynchronizeBodyState();
        }
    }

    /// <summary>Gets the side of the images the networks work on now.</summary>
    /// <returns>4 * 2^<see cref="CurrentResolutionLevel"/>.</returns>
    public int GetCurrentResolution() => 4 << CurrentResolutionLevel;

    /// <summary>Creates a progressive GAN.</summary>
    /// <param name="options">The settings; those of the paper's 1024x1024 model when null.</param>
    /// <param name="generatorOptimizer">The generator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The discriminator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="lossFunction">
    /// The loss of the discriminator's scores against 1 for real and 0 for generated images; the Wasserstein loss when null.
    /// </param>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public ProgressiveGAN(
        ProgressiveGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(GeneratorArchitecture(options ??= new ProgressiveGANOptions()),
            DiscriminatorArchitecture(options),
            InputType.ThreeDimensional,
            generatorOptimizer,
            discriminatorOptimizer,
            lossFunction,
            new GenerativeAdversarialNetworkOptions { MaxGradNorm = options.MaxGradNorm, DiscriminatorSteps = options.CriticIterations, Seed = options.Seed },
            OptimizerOptions(options),
            OptimizerOptions(options))
    {
        _options = options;
        Options = _options;
        _lossFunction = lossFunction;
        CurrentResolutionLevel = options.StartResolutionLevel;
        EnableGradientPenalty(options.GradientPenaltyWeight > 0.0, options.GradientPenaltyWeight);
        if (options.AverageDecay > 0.0) AveragedGenerator = GeneratorAverage<T>.Create(GeneratorArchitecture(options), Generator);
        SynchronizeBodyState();
    }

    private static AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> OptimizerOptions(ProgressiveGANOptions options)
    {
        var adam = CreateAdamOptimizerOptions(options.InitialLearningRate, options.Beta1, options.Beta2);
        adam.UseAdaptiveBetas = false;
        return adam;
    }

    private static NeuralNetworkArchitecture<T> GeneratorArchitecture(ProgressiveGANOptions options)
        => GanArchitectureSeed.Build(options.Seed, "generator", () => CreateGeneratorArchitecture(options));

    private static NeuralNetworkArchitecture<T> CreateGeneratorArchitecture(ProgressiveGANOptions options)
    {
        options.Validate();
        var body = new ProgressiveGeneratorBody<T>(options.LatentSize, options.ImageChannels, options.MaxResolutionLevel,
            options.GeneratorChannels, options.ChannelBudget, options.LeakySlope, options.UsePixelNormalization, options.NormalizeLatent,
            options.UseEqualizedLearningRate);
        int size = 4 << options.MaxResolutionLevel;
        return new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Medium,
            inputSize: options.LatentSize, outputSize: options.ImageChannels * size * size, layers: new List<ILayer<T>> { body });
    }

    private static NeuralNetworkArchitecture<T> DiscriminatorArchitecture(ProgressiveGANOptions options)
        => GanArchitectureSeed.Build(options.Seed, "discriminator", () => CreateDiscriminatorArchitecture(options));

    private static NeuralNetworkArchitecture<T> CreateDiscriminatorArchitecture(ProgressiveGANOptions options)
    {
        var body = new ProgressiveDiscriminatorBody<T>(options.ImageChannels, options.MaxResolutionLevel, options.DiscriminatorChannels,
            options.ChannelBudget, options.LeakySlope, options.UseMinibatchStdDev, options.MinibatchStdDevGroupSize, options.UseEqualizedLearningRate);
        int size = 4 << options.MaxResolutionLevel;
        return new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Medium, inputDepth: options.ImageChannels, inputHeight: size, inputWidth: size, outputSize: 1,
            layers: new List<ILayer<T>> { body });
    }

    /// <summary>Moves both networks on to the next size, whose layers start faded out (<see cref="Alpha"/> 0).</summary>
    /// <exception cref="InvalidOperationException">Thrown when the model grows by itself or is fully grown.</exception>
    public void Grow()
    {
        if (_options.AutomaticGrowth)
            throw new InvalidOperationException("The model grows by itself; set ProgressiveGANOptions.AutomaticGrowth to false to do it yourself.");
        if (CurrentResolutionLevel == MaxResolutionLevel)
            throw new InvalidOperationException($"The networks have reached their final size of {GetCurrentResolution()} pixels.");
        MoveTo(CurrentResolutionLevel + 1);
        _alpha = 0.0;
        SynchronizeBodyState();
    }

    private void MoveTo(int level)
    {
        if (level == CurrentResolutionLevel) return;
        CurrentResolutionLevel = level;
        if (!_options.ResetOptimizersOnGrowth) return;
        Generator.ResetBaseTrainOptimizerState();
        Discriminator.ResetBaseTrainOptimizerState();
    }

    // The paper's schedule: the first size settles; every further one fades in, then settles.
    private void FollowSchedule()
    {
        if (!_options.AutomaticGrowth) return;
        long beyondFirst = ImagesShown - _options.StabilizationImages;
        long perLevel = _options.FadeImages + _options.StabilizationImages;
        int start = _options.StartResolutionLevel;
        long grown = beyondFirst < 0 ? 0 : perLevel == 0 ? MaxResolutionLevel : 1 + beyondFirst / perLevel;
        MoveTo((int)Math.Min(MaxResolutionLevel, start + grown));
        bool latest = grown > 0 && start + grown <= MaxResolutionLevel && perLevel > 0;
        long within = latest ? beyondFirst % perLevel : _options.FadeImages;
        _alpha = within < _options.FadeImages ? (double)within / _options.FadeImages : 1.0;
        SynchronizeBodyState();
    }

    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        SynchronizeBodyState();
    }

    // Inherited prediction and discrimination methods call the inner networks directly.
    private void SynchronizeBodyState()
    {
        GeneratorBody(Generator);
        if (AveragedGenerator is { } average) GeneratorBody(average);
        DiscriminatorBody();
    }

    private ProgressiveGeneratorBody<T> GeneratorBody(NeuralNetworkBase<T> network)
    {
        var body = (ProgressiveGeneratorBody<T>)network.Layers[0];
        body.Level = CurrentResolutionLevel;
        body.Alpha = _alpha;
        return body;
    }

    private ProgressiveDiscriminatorBody<T> DiscriminatorBody()
    {
        var body = (ProgressiveDiscriminatorBody<T>)Discriminator.Layers[0];
        body.Level = CurrentResolutionLevel;
        body.Alpha = _alpha;
        return body;
    }

    internal override int FeatureLayerCount => CurrentResolutionLevel + 1;

    internal override (Tensor<T> Scores, List<Tensor<T>> Features) DiscriminatorFeatures(Tensor<T> images, int[] layers)
    {
        var maps = new List<Tensor<T>>();
        var scores = DiscriminatorBody().Score(images, _stepAlpha ?? One(_alpha), CurrentResolutionLevel, _alpha < 1.0, maps);
        return (scores, maps.Where((_, level) => Array.IndexOf(layers, level) >= 0).ToList());
    }

    private Tensor<T> One(double value)
    {
        var tensor = new Tensor<T>([1]);
        Engine.TensorFill(tensor, NumOps.FromDouble(value));
        return tensor;
    }

    /// <summary>Runs one training iteration at the size the networks have grown to, and grows them on schedule.</summary>
    /// <param name="input">The noise, [batch, <see cref="LatentSize"/>].</param>
    /// <param name="expectedOutput">As many real images of the final size.</param>
    /// <returns>Always true: the iteration is this model's training step.</returns>
    /// <exception cref="ArgumentException">Thrown when a shape does not fit.</exception>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        var noise = WithBatchAxis(input, InputType.OneDimensional);
        var images = WithBatchAxis(expectedOutput, InputType.ThreeDimensional);
        if (noise.Rank != 2 || noise.Shape[1] != LatentSize)
            throw new ArgumentException($"The noise must be [batch, {LatentSize}]; got [{string.Join(", ", noise._shape)}].", nameof(input));
        int batch = noise.Shape[0], size = 4 << MaxResolutionLevel;
        if (images.Rank != 4 || images.Shape[0] != batch || images.Shape[1] != _options.ImageChannels || images.Shape[2] != size || images.Shape[3] != size)
            throw new ArgumentException(
                $"The images must be [{batch}, {_options.ImageChannels}, {size}, {size}]; got [{string.Join(", ", images._shape)}].", nameof(expectedOutput));

        FollowSchedule();
        Generator.SetTrainingMode(true);
        Discriminator.SetTrainingMode(true);
        var alpha = One(_alpha);
        var realImages = RealImages(images, alpha);
        T discriminatorLoss = NumOps.Zero;
        for (int step = 0; step < _options.CriticIterations; step++)
            discriminatorLoss = StepDiscriminator(realImages, step == 0 ? noise : GenerateRandomNoiseTensor(batch, LatentSize), alpha);
        T generatorLoss = StepGenerator(realImages, noise, alpha);

        RecordLosses(discriminatorLoss, generatorLoss);
        ImagesShown += (long)batch * _options.CriticIterations;
        if (AveragedGenerator is { } average) GeneratorAverage<T>.Update(average, Generator, _options.AverageDecay);
        return true;
    }

    // Shrunk to the current size and, while it fades in, blended with the next smaller one (section 2). The first size has
    // no smaller one, so neither the networks nor the real images fade there, whatever Alpha is.
    private Tensor<T> RealImages(Tensor<T> images, Tensor<T> alpha)
    {
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        images = DiscriminatorBody().Shrink(images, MaxResolutionLevel - CurrentResolutionLevel);
        return CurrentResolutionLevel > 0 && _alpha < 1.0
            ? ProgressiveGanArchitecture.Blend(Engine, Engine.Upsample(ProgressiveGanArchitecture.Halve(Engine, images), 2, 2), images, alpha)
            : images;
    }

    // Only capture the phase, never a training tensor or its arena. Score at the saved resolution
    // with the current critic weights even when Grow() has changed the public inference resolution.
    private Func<Tensor<T>, List<Tensor<T>>?, Tensor<T>> CriticAt(int level, double alpha)
        => (images, features) => DiscriminatorBody().Score(images, One(alpha), level, alpha < 1.0, features);

    private T StepDiscriminator(Tensor<T> realImages, Tensor<T> noise, Tensor<T> alpha)
    {
        int level = CurrentResolutionLevel;
        bool fading = _alpha < 1.0;
        Tensor<T> fakeImages;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            fakeImages = Engine.StopGradient(GeneratorBody(Generator).Generate(noise, alpha, level, fading));
        RememberBatch(realImages, fakeImages, CriticAt(level, _alpha));
        int[] shape = realImages._shape;
        int length = realImages.Length;
        var body = DiscriminatorBody();
        return Step(Discriminator, StepInputPacking<T>.Pack(realImages, fakeImages, alpha,
            TrainingObjective<T>.Weight(NumOps.FromDouble(_options.DriftPenalty))), data =>
        {
            var real = StepInputPacking<T>.Slice(data, 0, shape);
            var fake = StepInputPacking<T>.Slice(data, length, shape);
            var fade = StepInputPacking<T>.Slice(data, 2 * length, [1]);
            Tensor<T> Critic(Tensor<T> images) => body.Score(images, fade, level, fading, null);
            var realScores = Critic(real);
            var fakeScores = Critic(fake);
            var loss = _lossFunction is null
                ? Engine.TensorSubtract(Mean(fakeScores), Mean(realScores))
                : Engine.TensorAdd(AdversarialLoss(realScores, targetIsReal: true), AdversarialLoss(fakeScores, targetIsReal: false));
            if (_options.DriftPenalty > 0.0)
                loss = Engine.TensorAdd(loss, TrainingObjective<T>.Scale(Mean(Engine.TensorMultiply(realScores, realScores)),
                    StepInputPacking<T>.Slice(data, 2 * length + 1, [1])));
            return WithGradientPenalty(loss, real, fake, Critic);
        });
    }

    private T StepGenerator(Tensor<T> realImages, Tensor<T> noise, Tensor<T> alpha)
    {
        int level = CurrentResolutionLevel;
        bool fading = _alpha < 1.0, matchFeatures = MatchesFeatures;
        int[] noiseShape = noise._shape, imageShape = realImages._shape;
        int noiseLength = noise.Length;
        var generator = GeneratorBody(Generator);
        var discriminator = DiscriminatorBody();
        var data = matchFeatures ? StepInputPacking<T>.Pack(noise, alpha, realImages, FeatureMatchingScale()) : StepInputPacking<T>.Pack(noise, alpha);
        return Step(Generator, data, packed =>
        {
            var fade = StepInputPacking<T>.Slice(packed, noiseLength, [1]);
            var maps = new List<Tensor<T>>();
            var generated = generator.Generate(StepInputPacking<T>.Slice(packed, 0, noiseShape), fade, level, fading);
            var scores = discriminator.Score(generated, fade, level, fading, matchFeatures ? maps : null);
            var loss = _lossFunction is null ? Engine.TensorNegate(Mean(scores)) : AdversarialLoss(scores, targetIsReal: true);
            if (!matchFeatures) return loss;
            var layers = FeatureLayers();
            _stepAlpha = fade;
            try
            {
                return WithFeatureMatching(loss, StepInputPacking<T>.Slice(packed, noiseLength + 1, imageShape),
                    maps.Where((_, index) => Array.IndexOf(layers, index) >= 0).ToList(),
                    StepInputPacking<T>.Slice(packed, noiseLength + 1 + realImages.Length, [1]));
            }
            finally
            {
                _stepAlpha = null;
            }
        });
    }

    private Tensor<T> Mean(Tensor<T> values) => Engine.ReduceMean(values, Enumerable.Range(0, values.Rank).ToArray(), keepDims: false);

    // Each size, with and without fading, has its own compiled steps.
    private T Step(NeuralNetworkBase<T> network, Tensor<T> data, Func<Tensor<T>, Tensor<T>> loss)
        => TrainAdversarialStep(network, data, loss, $"{CurrentResolutionLevel} {_alpha < 1.0} {_options.DriftPenalty > 0.0}");

    /// <summary>Generates images of the final size, at the detail the networks have grown to.</summary>
    /// <param name="input">The noise, [batch, <see cref="LatentSize"/>] or one row.</param>
    /// <returns>The images.</returns>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var body = GeneratorBody(AveragedGenerator ?? Generator);
        var rows = WithBatchAxis(input, InputType.OneDimensional);
        if (DifferentiablePrediction) return body.Forward(rows);
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return body.Forward(rows).Clone();
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "ProgressiveGAN";
        metadata.SetProperty("ModelType", "ProgressiveGAN");
        metadata.SetProperty("LatentSize", LatentSize);
        metadata.SetProperty("MaxResolutionLevel", MaxResolutionLevel);
        metadata.SetProperty("CurrentResolutionLevel", CurrentResolutionLevel);
        metadata.SetProperty("CurrentResolution", GetCurrentResolution());
        metadata.SetProperty("ImagesShown", ImagesShown);
        return metadata;
    }
}
