using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// What pix2pix and CycleGAN share: their published networks, losses and optimizers, and the pass that translates an
/// image.
/// </summary>
internal static class ImageTranslationNetworks<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>The published generator for images with the given channels.</summary>
    internal static NeuralNetworkArchitecture<T> Generator(ImageTranslationGanOptions options, int inputChannels, int outputChannels,
        string component = "generator")
        => GanArchitectureSeed.Build(options.Seed, component, () => CreateGenerator(options, inputChannels, outputChannels));

    private static NeuralNetworkArchitecture<T> CreateGenerator(ImageTranslationGanOptions options, int inputChannels, int outputChannels)
    {
        LayerBase<T> body;
        if (options.Generator == ImageTranslationGeneratorType.ResNet)
        {
            body = new ResNetTranslationBody<T>(inputChannels, outputChannels, options.GeneratorChannels, options.ResidualBlocks,
                options.Normalization, options.ResidualPadding, options.DropoutRate, options.Initialization, options.InitializationGain);
        }
        else
        {
            int multiple = 1 << options.UNetDepth;
            if (options.ImageHeight % multiple != 0 || options.ImageWidth % multiple != 0)
                throw new ArgumentException(
                    $"A U-Net with {options.UNetDepth} levels needs an ImageHeight and ImageWidth divisible by {multiple}; got "
                    + $"{options.ImageHeight}x{options.ImageWidth}. Set UNetDepth to match the images (7 for 128x128).", nameof(options));
            body = new UNetTranslationBody<T>(inputChannels, outputChannels, options.GeneratorChannels, options.UNetDepth,
                options.Normalization, options.DropoutRate, options.Initialization, options.InitializationGain);
        }

        return Architecture(options, inputChannels, outputChannels * options.ImageHeight * options.ImageWidth,
            NeuralNetworkTaskType.Generative, body);
    }

    /// <summary>The published discriminator for images with <paramref name="channels"/> channels.</summary>
    internal static NeuralNetworkArchitecture<T> Discriminator(ImageTranslationGanOptions options, int channels,
        string component = "discriminator")
        => GanArchitectureSeed.Build(options.Seed, component, () => CreateDiscriminator(options, channels));

    private static NeuralNetworkArchitecture<T> CreateDiscriminator(ImageTranslationGanOptions options, int channels)
    {
        int layers = options.Discriminator == ImageTranslationDiscriminatorType.Pixel ? 0 : options.DiscriminatorLayers;
        int height = PatchDiscriminatorBody<T>.ScoreSize(options.ImageHeight, layers);
        int width = PatchDiscriminatorBody<T>.ScoreSize(options.ImageWidth, layers);
        if (height < 1 || width < 1)
            throw new ArgumentException(
                $"A patch discriminator with {layers} layers judges patches larger than a {options.ImageHeight}x{options.ImageWidth} "
                + "image. Set fewer DiscriminatorLayers.", nameof(options));
        return Architecture(options, channels, height * width, NeuralNetworkTaskType.BinaryClassification,
            new PatchDiscriminatorBody<T>(channels, options.DiscriminatorChannels, layers, options.Normalization,
                options.Initialization, options.InitializationGain));
    }

    private static NeuralNetworkArchitecture<T> Architecture(ImageTranslationGanOptions options, int channels, int outputSize,
        NeuralNetworkTaskType task, LayerBase<T> body)
        => new(InputType.ThreeDimensional, task, NetworkComplexity.Deep, inputHeight: options.ImageHeight,
            inputWidth: options.ImageWidth, inputDepth: channels, outputSize: outputSize, layers: new List<ILayer<T>> { body });

    /// <summary>The network of <paramref name="architecture"/>, which clips its gradients at the model's own norm.</summary>
    internal static NeuralNetworkBase<T> Network(NeuralNetworkArchitecture<T> architecture, InputType inputType, double maxGradNorm)
        => inputType == InputType.ThreeDimensional
            ? new ConvolutionalNeuralNetwork<T>(architecture, options: new ConvolutionalNeuralNetworkOptions { MaxGradNorm = maxGradNorm })
            : new FeedForwardNeuralNetwork<T>(architecture, options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = maxGradNorm });

    /// <summary>The model's own architecture: the generator's input and output.</summary>
    internal static NeuralNetworkArchitecture<T> Combined(NeuralNetworkArchitecture<T> generator, InputType inputType)
    {
        if (generator is null) throw new ArgumentNullException(nameof(generator), "The generator architecture cannot be null.");
        return inputType == InputType.ThreeDimensional
            ? new(inputType, NeuralNetworkTaskType.Generative, NetworkComplexity.Deep, inputHeight: generator.InputHeight,
                inputWidth: generator.InputWidth, inputDepth: generator.InputDepth, outputSize: generator.OutputSize)
            : new(inputType, NeuralNetworkTaskType.Generative, NetworkComplexity.Deep, inputSize: generator.InputSize,
                outputSize: generator.OutputSize);
    }

    /// <summary>
    /// The published optimizer: Adam at a constant rate that then falls linearly to zero, one step of the schedule per
    /// epoch.
    /// </summary>
    internal static AdamOptimizer<T, Tensor<T>, Tensor<T>> Optimizer(NeuralNetworkBase<T> network, ImageTranslationGanOptions options)
        => new(network, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = options.InitialLearningRate,
            Beta1 = options.Beta1,
            Beta2 = options.Beta2,
            // The library clamps the betas to [0.8, ...] when it adapts them; the published beta of 0.5 lies outside.
            UseAdaptiveBetas = false,
            EnableGradientClipping = options.MaxGradNorm > 0.0,
            MaxGradientNorm = options.MaxGradNorm,
            LearningRateScheduler = Schedule(options),
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
        });

    // networks.py, get_scheduler: the rate times 1 - max(0, epoch + 1 - constant) / (decay + 1), epochs from 0.
    private static ILearningRateScheduler Schedule(ImageTranslationGanOptions options)
    {
        var constant = new ConstantLRScheduler(options.InitialLearningRate);
        if (options.DecayEpochs == 0) return constant;
        var decay = new PolynomialLRScheduler(options.InitialLearningRate, options.DecayEpochs + 1);
        return options.ConstantRateEpochs == 1
            ? decay
            : new SequentialLRScheduler([constant, decay], [options.ConstantRateEpochs - 1]);
    }

    /// <summary>The loss of a discriminator's scores against "all real" or "all generated".</summary>
    internal static Tensor<T> AdversarialLoss(NeuralNetworkBase<T> discriminator, Tensor<T> scores, bool targetIsReal, AdversarialLossType kind)
    {
        switch (kind)
        {
            case AdversarialLossType.LeastSquares:
                var difference = targetIsReal ? Engine.TensorAddScalar(scores, NumOps.FromDouble(-1.0)) : scores;
                return Mean(Engine.TensorMultiply(difference, difference));
            case AdversarialLossType.Wasserstein:
                return targetIsReal ? Engine.TensorNegate(Mean(scores)) : Mean(scores);
            default:
                return discriminator.BinaryCrossEntropyOnTape(scores, targetIsReal);
        }
    }

    internal static Tensor<T> MeanAbsoluteError(Tensor<T> images, Tensor<T> targets)
        => Mean(Engine.TensorAbs(Engine.TensorSubtract(images, targets)));

    private static Tensor<T> Mean(Tensor<T> values)
        => Engine.ReduceMean(values, Enumerable.Range(0, values.Rank).ToArray(), keepDims: false);

    /// <summary>
    /// The generator's image. Outside evaluation mode it is drawn as in training, with dropout and the images' own
    /// statistics, and leaves the gathered statistics alone.
    /// </summary>
    internal static Tensor<T> Translate(NeuralNetworkBase<T> generator, Tensor<T> images, bool evaluationMode)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        var input = images;
        if (input.Rank == 2 && generator.Architecture.InputType == InputType.ThreeDimensional)
        {
            int c = generator.Architecture.InputDepth;
            int h = generator.Architecture.InputHeight;
            int w = generator.Architecture.InputWidth;
            if (c > 0 && h > 0 && w > 0 && input._shape[1] == c * h * w)
            {
                input = AiDotNetEngine.Current.Reshape(input, new[] { input._shape[0], c, h, w });
            }
        }

        bool wasTraining = generator.IsTrainingMode;
        generator.SetTrainingMode(!evaluationMode);
        try
        {
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
                && (evaluationMode || !HasMutableTrainingState(generator)))
            {
                var current = input;
                foreach (var layer in generator.Layers)
                {
                    current = layer.Forward(current);
                }

                return current;
            }

            return evaluationMode ? generator.Predict(input) : generator.PredictInTrainingMode(input);
        }
        finally
        {
            generator.SetTrainingMode(wasTraining);
        }
    }

    private static bool HasMutableTrainingState(NeuralNetworkBase<T> generator)
    {
        foreach (var layer in generator.Layers)
        {
            if (LayerHasMutableTrainingState(layer))
            {
                return true;
            }
        }

        return false;
    }

    private static bool LayerHasMutableTrainingState(ILayer<T> layer)
    {
        if (layer is DropoutLayer<T>)
        {
            return true;
        }

        if (layer is LayerBase<T> concrete && concrete.GetRegisteredBuffers().Count > 0)
        {
            return true;
        }

        foreach (var sub in layer.GetSubLayers())
        {
            if (LayerHasMutableTrainingState(sub))
            {
                return true;
            }
        }

        return false;
    }
}

/// <summary>
/// Earlier generated images that a discriminator is shown again (Shrivastava et al. 2017), so that it does not forget
/// what the generator used to paint. Once the pool is full, half of the images shown come from it.
/// </summary>
internal sealed class GeneratedImagePool<T>
{
    private readonly int _size;
    private readonly Random _random;
    private readonly List<Tensor<T>> _images = new();

    internal GeneratedImagePool(int size, Random random)
    {
        _size = size;
        _random = random;
    }

    internal int Count => _images.Count;

    /// <summary>The images to show in place of the newest ones, one for one.</summary>
    internal Tensor<T> Query(Tensor<T> newest)
    {
        if (_size == 0) return newest;
        var engine = AiDotNetEngine.Current;
        // The pool outlives the step, so its images must not live in the step's own memory.
        using var ownArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var ownScope = AiDotNet.Tensors.Engines.TensorScope.Suspend();
        var shown = Enumerable.Range(0, newest.Shape[0]).Select(row =>
        {
            var image = engine.TensorNarrow(newest, 0, row, 1).Clone();
            if (_images.Count < _size)
            {
                _images.Add(image);
                return image;
            }

            if (_random.NextDouble() <= 0.5) return image;
            int slot = _random.Next(_size);
            var earlier = _images[slot];
            _images[slot] = image;
            return earlier;
        }).ToArray();
        return shown.Length == 1 ? shown[0] : engine.TensorConcatenate(shown, 0);
    }
}
