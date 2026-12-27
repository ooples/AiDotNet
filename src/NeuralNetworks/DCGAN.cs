using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Regularization;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Deep Convolutional Generative Adversarial Network (DCGAN), an architecture that uses
/// convolutional and transposed convolutional layers with specific design guidelines for stable training.
/// </summary>
/// <remarks>
/// <para>
/// DCGAN introduces several architectural constraints that improve training stability:
/// - Replace pooling layers with strided convolutions (discriminator) and fractional-strided
///   convolutions/transposed convolutions (generator)
/// - Use batch normalization in both generator and discriminator
/// - Remove fully connected hidden layers for deeper architectures
/// - Use ReLU activation in generator for all layers except output (uses Tanh)
/// - Use LeakyReLU activation in discriminator for all layers
/// </para>
/// <para><b>For Beginners:</b> DCGAN is an improved version of the basic GAN that uses specific
/// design patterns to make training more stable and produce higher quality images.
///
/// Key improvements over vanilla GAN:
/// - Uses convolutional layers specifically designed for images
/// - Includes batch normalization to stabilize training
/// - Follows proven architectural guidelines
/// - Produces sharper, more realistic images
///
/// Reference: Radford et al., "Unsupervised Representation Learning with Deep Convolutional
/// Generative Adversarial Networks" (2015)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var model = new DCGAN&lt;float&gt;(new DCGANOptions { ImageHeight = 32, ImageWidth = 32 });
/// // Real images in [-1, 1], and as many rows of noise.
/// var images = Tensor&lt;float&gt;.CreateRandom(64, 3, 32, 32);
/// var noise = model.GenerateRandomNoiseTensor(64, 100);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(model)
///     .Build(noise, images);
/// var generated = result.Predict(model.GenerateRandomNoiseTensor(4, 100));
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks", "https://arxiv.org/abs/1511.06434", Year = 2016, Authors = "Alec Radford, Luke Metz, Soumith Chintala")]
public partial class DCGAN<T> : GenerativeAdversarialNetwork<T>
{
    private readonly DCGANOptions _options;

    /// <summary>Creates a DCGAN.</summary>
    /// <param name="options">The settings; those of the authors' code when null.</param>
    /// <param name="generatorOptimizer">The generator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="discriminatorOptimizer">The discriminator's optimizer; Adam with the configured rates when null.</param>
    /// <param name="lossFunction">
    /// The loss of the discriminator's scores against 1 for real and 0 for generated images; binary cross-entropy when null.
    /// The scores are logits.
    /// </param>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range or the settings do not fit together.</exception>
    public DCGAN(
        DCGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generatorOptimizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? discriminatorOptimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(GeneratorArchitecture(options ??= new DCGANOptions()),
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
    }

    private static AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> OptimizerOptions(DCGANOptions options)
    {
        var adam = CreateAdamOptimizerOptions(options.InitialLearningRate, options.Beta1, options.Beta2);
        adam.UseAdaptiveBetas = false;
        adam.Regularization = options.WeightDecay > 0.0
            ? new L2Regularization<T, Tensor<T>, Tensor<T>>(new RegularizationOptions { Type = RegularizationType.L2, Strength = options.WeightDecay })
            : new NoRegularization<T, Tensor<T>, Tensor<T>>();
        return adam;
    }

    // How often the images are halved: until the shorter side has 4 to 7 pixels. The authors' 64x64 images take four steps.
    private static int Stages(DCGANOptions options)
    {
        options.Validate();
        int stages = 0;
        for (int side = Math.Min(options.ImageHeight, options.ImageWidth); side >= 8; side /= 2) stages++;
        int multiple = 1 << stages;
        if (stages == 0 || options.ImageHeight % multiple != 0 || options.ImageWidth % multiple != 0)
            throw new ArgumentException(
                $"DCGAN halves {options.ImageHeight}x{options.ImageWidth} images {stages} times. Use sides of at least 8 pixels "
                + $"that {multiple} divides, such as 28, 32 or 64.", nameof(options));
        return stages;
    }

    private static NormalInitializationStrategy<T> Weights(DCGANOptions options)
        => new(0.0, options.InitializationDeviation);

    // The scale of a batch normalization starts at N(1, deviation), its shift at 0.
    private static BatchNormalizationLayer<T> Normalization(DCGANOptions options, int features, int position,
        int height = 0, int width = 0)
    {
        // Image batches keep their per-sample [C,H,W] shape while learning one scale and shift per channel.
        var layer = new BatchNormalizationLayer<T>(epsilon: 1e-8, momentum: 0.9);
        layer.ResolveFromShape(height > 0 ? [features, height, width] : [features]);
        InitializationStrategyBase<T> scale = new NormalInitializationStrategy<T>(1.0, options.InitializationDeviation);
        // Without a seed of its own the model follows the process-wide one, as its other layers do.
        var strategy = (options.Seed ?? NeuralNetworkArchitecture<T>.DefaultRandomSeedOverride) is { } seed
            ? scale.WithSeededRandom(RandomHelper.CreateSeededRandom(unchecked(seed * 31 + position)))
            : scale;
        strategy.InitializeWeights(layer.GetGamma(), features, features);
        return layer;
    }

    // train_uncond_dcgan.py, gen: a projection of the noise and transposed convolutions of stride 2, all without bias.
    private static NeuralNetworkArchitecture<T> GeneratorArchitecture(DCGANOptions options)
        => GanArchitectureSeed.Build(options.Seed, "generator", () => CreateGeneratorArchitecture(options));

    private static NeuralNetworkArchitecture<T> CreateGeneratorArchitecture(DCGANOptions options)
    {
        int stages = Stages(options);
        int channels = options.GeneratorChannels << (stages - 1);
        int height = options.ImageHeight >> stages, width = options.ImageWidth >> stages;
        var layers = new List<ILayer<T>>
        {
            new DenseLayer<T>(channels * height * width, (IActivationFunction<T>)new IdentityActivation<T>(), Weights(options), BiasMode.Never),
            Normalization(options, channels * height * width, 0),
            new ActivationLayer<T>((IActivationFunction<T>)new ReLUActivation<T>()),
            new ReshapeLayer<T>([channels, height, width]),
        };
        for (int stage = 1; stage <= stages; stage++)
        {
            bool last = stage == stages;
            int next = last ? options.ImageChannels : channels / 2;
            layers.Add(new ImageUpsamplingLayer<T>(channels, next, options.KernelSize, 2, (options.KernelSize - 1) / 2,
                options.KernelSize % 2, useBias: false, Weights(options)));
            if (!last) layers.Add(Normalization(options, next, stage, height << stage, width << stage));
            layers.Add(new ActivationLayer<T>(last ? (IActivationFunction<T>)new TanhActivation<T>() : new ReLUActivation<T>()));
            channels = next;
        }

        return new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Medium,
            inputSize: options.LatentSize, outputSize: options.ImageChannels * options.ImageHeight * options.ImageWidth, layers: layers);
    }

    // train_uncond_dcgan.py, discrim: convolutions of stride 2 and one weight per remaining feature, all without bias. The
    // authors' final sigmoid is part of the loss here.
    private static NeuralNetworkArchitecture<T> DiscriminatorArchitecture(DCGANOptions options)
        => GanArchitectureSeed.Build(options.Seed, "discriminator", () => CreateDiscriminatorArchitecture(options));

    private static NeuralNetworkArchitecture<T> CreateDiscriminatorArchitecture(DCGANOptions options)
    {
        int stages = Stages(options);
        var layers = new List<ILayer<T>>();
        int channels = options.ImageChannels;
        for (int stage = 0; stage < stages; stage++)
        {
            int next = options.DiscriminatorChannels << stage;
            layers.Add(ConvolutionalLayer<T>.WithInputDepth(channels, next, options.KernelSize, 2, (options.KernelSize - 1) / 2,
                initializationStrategy: Weights(options), biasMode: BiasMode.Never));
            if (stage > 0) layers.Add(Normalization(options, next, 100 + stage,
                options.ImageHeight >> (stage + 1), options.ImageWidth >> (stage + 1)));
            layers.Add(new ActivationLayer<T>((IActivationFunction<T>)new LeakyReLUActivation<T>(options.LeakySlope)));
            channels = next;
        }

        layers.Add(new FlattenLayer<T>());
        layers.Add(new DenseLayer<T>(1, (IActivationFunction<T>)new IdentityActivation<T>(), Weights(options), BiasMode.Never));
        return new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Medium, inputDepth: options.ImageChannels, inputHeight: options.ImageHeight, inputWidth: options.ImageWidth,
            outputSize: 1, layers: layers);
    }

    /// <summary>Draws noise for the generator from <see cref="DCGANOptions.LatentDistribution"/>.</summary>
    /// <param name="batchSize">The number of rows.</param>
    /// <param name="noiseSize">The length of a row; the model's latent size.</param>
    /// <returns>The noise, [batchSize, noiseSize].</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a size is not positive.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the distribution was changed to an undefined value.</exception>
    public override Tensor<T> GenerateRandomNoiseTensor(int batchSize, int noiseSize)
    {
        if (_options.LatentDistribution == GanLatentDistribution.Normal) return base.GenerateRandomNoiseTensor(batchSize, noiseSize);
        if (_options.LatentDistribution != GanLatentDistribution.Uniform)
            throw new InvalidOperationException($"{_options.LatentDistribution} is not a defined GanLatentDistribution value.");
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");
        if (noiseSize <= 0) throw new ArgumentOutOfRangeException(nameof(noiseSize), noiseSize, "Noise size must be positive.");
        return Engine.TensorRandomUniformRange<T>([batchSize, noiseSize], NumOps.FromDouble(-1.0), NumOps.One, Random.Next());
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _options.EvaluationMode
            ? base.PredictCore(input)
            : ImageTranslationNetworks<T>.Translate(Generator, WithBatchAxis(input, InputType.OneDimensional), evaluationMode: false);
}
