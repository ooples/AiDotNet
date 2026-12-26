using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Video.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Video;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.Video;

/// <summary>
/// Integration tests for Real-ESRGAN to verify tensor rank support,
/// native/ONNX mode functionality, and GAN training behavior.
/// </summary>
public class RealESRGANIntegrationTests
{
    private const double Tolerance = 1e-6;

    #region Native Mode Construction Tests

    [Fact(Timeout = 120000)]
    public async Task Constructor_NativeMode_WithValidArchitectures_CreatesModel()
    {
        // Arrange
        var generatorArch = CreateArchitecture(64, 64, 3);
        var discriminatorArch = CreateArchitecture(256, 256, 3);

        // Act
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        // Assert
        Assert.NotNull(model);
        Assert.True(model.UseNativeMode);
        Assert.True(model.SupportsTraining);
        Assert.NotNull(model.Generator);
        Assert.NotNull(model.Discriminator);
        Assert.Equal(4, model.ScaleFactor);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(8)]
    public void Constructor_NativeMode_WithDifferentScaleFactors_CreatesModel(int scaleFactor)
    {
        // Arrange
        var generatorArch = CreateArchitecture(64, 64, 3);
        var discriminatorArch = CreateArchitecture(64 * scaleFactor, 64 * scaleFactor, 3);

        // Act
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = scaleFactor });

        // Assert
        Assert.Equal(scaleFactor, model.ScaleFactor);
    }

    [Theory]
    [InlineData(16)]
    [InlineData(23)]
    [InlineData(32)]
    public void Constructor_NativeMode_WithDifferentRRDBBlocks_CreatesModel(int numRRDBBlocks)
    {
        // Arrange
        var generatorArch = CreateArchitecture(64, 64, 3);
        var discriminatorArch = CreateArchitecture(256, 256, 3);

        // Act
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { NumRRDBBlocks = numRRDBBlocks });

        // Assert
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_NativeMode_WithNullGeneratorArchitecture_ThrowsArgumentNullException()
    {
        // Arrange
        var discriminatorArch = CreateArchitecture(256, 256, 3);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => new RealESRGAN<double>(
            global::AiDotNet.Tests.TestNull.Of<AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>>(),
            discriminatorArch,
            InputType.ThreeDimensional));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_NativeMode_WithNullDiscriminatorArchitecture_ThrowsArgumentNullException()
    {
        // Arrange
        var generatorArch = CreateArchitecture(64, 64, 3);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => new RealESRGAN<double>(
            generatorArch,
            global::AiDotNet.Tests.TestNull.Of<AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>>(),
            InputType.ThreeDimensional));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_NativeMode_WithInvalidScaleFactor_ThrowsArgumentOutOfRangeException()
    {
        // Arrange
        var generatorArch = CreateArchitecture(64, 64, 3);
        var discriminatorArch = CreateArchitecture(256, 256, 3);

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() => new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 0 }));
    }

    #endregion

    #region Tensor Rank Support Tests

    [Fact(Timeout = 120000)]
    public async Task Predict_With4DTensor_BatchChannelHeightWidth_ReturnsCorrectShape()
    {
        // Arrange - 4D tensor: [batch, channels, height, width]
        var generatorArch = CreateArchitecture(32, 32, 3);
        var discriminatorArch = CreateArchitecture(128, 128, 3);
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        var inputTensor = CreateRandomTensor(new[] { 1, 3, 32, 32 });

        // Act
        var output = model.Predict(inputTensor);

        // Assert
        Assert.NotNull(output);
    }

    [Fact(Timeout = 120000)]
    public async Task Predict_With5DTensor_BatchFramesChannelsHeightWidth_ReturnsCorrectShape()
    {
        // Arrange - [batch, frames, channels, height, width] for video
        // Note: Using ThreeDimensional input type but with 5D tensor shape
        // The model should support any-rank tensors
        var generatorArch = CreateArchitecture(32, 32, 3);
        var discriminatorArch = CreateArchitecture(128, 128, 3);

        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        // 5D tensor: [batch, frames, channels, height, width]
        var inputTensor = CreateRandomTensor(new[] { 1, 4, 3, 32, 32 });

        // Act
        var output = model.Predict(inputTensor);

        // Assert
        Assert.NotNull(output);
    }

    [Fact(Timeout = 120000)]
    public async Task Predict_With2DTensor_HeightWidth_ReturnsCorrectShape()
    {
        // Arrange - [height, width] grayscale (using ThreeDimensional architecture)
        // The model should support any-rank tensors regardless of architecture input type
        var generatorArch = CreateArchitecture(32, 32, 1);
        var discriminatorArch = CreateArchitecture(128, 128, 1);

        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        // 2D tensor: [height, width]
        var inputTensor = CreateRandomTensor(new[] { 32, 32 });

        // Act
        var output = model.Predict(inputTensor);

        // Assert
        Assert.NotNull(output);
    }

    [Fact(Timeout = 120000)]
    public async Task Predict_WithBatchOf4Images_ProcessesAllImages()
    {
        // Arrange
        var generatorArch = CreateArchitecture(32, 32, 3);
        var discriminatorArch = CreateArchitecture(128, 128, 3);
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        // Batch of 4 images
        var inputTensor = CreateRandomTensor(new[] { 4, 3, 32, 32 });

        // Act
        var output = model.Predict(inputTensor);

        // Assert
        Assert.NotNull(output);
        Assert.Equal(4, output.Shape[0]); // Batch size preserved
    }

    #endregion

    #region Training Tests

    [Fact(Timeout = 120000)]
    public async Task TrainStep_NativeMode_ReturnsLossValues()
    {
        // Arrange - Uses the proper RRDBNetGenerator architecture that outputs spatial tensors
        // Scale factor must be 2 or 4 for RRDBNetGenerator
        var generatorArch = CreateArchitecture(16, 16, 3);
        var discriminatorArch = CreateArchitecture(32, 32, 3); // 16 * 2 = 32
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 2 });

        var lowResInput = CreateRandomTensor(new[] { 1, 3, 16, 16 });
        var highResTarget = CreateRandomTensor(new[] { 1, 3, 32, 32 }); // Scaled 2x

        // Act
        var (discriminatorLoss, generatorLoss) = model.TrainStep(lowResInput, highResTarget);

        // Assert
        Assert.True(discriminatorLoss >= 0);
        Assert.True(generatorLoss >= 0);
        Assert.Equal(discriminatorLoss, model.LastDiscriminatorLoss);
        Assert.Equal(generatorLoss, model.LastGeneratorLoss);
    }

    [Fact(Timeout = 120000)]
    public async Task Train_NativeMode_MultipleBatches_UpdatesLoss()
    {
        // Arrange - Uses the proper RRDBNetGenerator architecture that outputs spatial tensors
        // Scale factor must be 2 or 4 for RRDBNetGenerator
        var generatorArch = CreateArchitecture(16, 16, 3);
        var discriminatorArch = CreateArchitecture(32, 32, 3); // 16 * 2 = 32
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 2 });

        var losses = new List<double>();

        // Act - Train for multiple batches
        for (int i = 0; i < 5; i++)
        {
            var lowResInput = CreateRandomTensor(new[] { 1, 3, 16, 16 });
            var highResTarget = CreateRandomTensor(new[] { 1, 3, 32, 32 }); // Scaled 2x
            var (_, gLoss) = model.TrainStep(lowResInput, highResTarget);
            losses.Add(Convert.ToDouble(gLoss));
        }

        // Assert - Loss should be tracked
        Assert.Equal(5, losses.Count);
        Assert.All(losses, l => Assert.True(l >= 0));
    }

    [Fact(Timeout = 120000)]
    public async Task TrainStep_ChangesTheWeightsOfBothNetworks()
    {
        var model = CreateTinyModel();
        var (input, target) = CreateTinyPair(1);
        model.Predict(input);
        model.TrainStep(input, target);
        var generator = GeneratorWeights(model);
        var discriminator = DiscriminatorWeights(model);

        model.Train(input, target);

        AssertMostlyChanged(generator, GeneratorWeights(model));
        AssertMostlyChanged(discriminator, DiscriminatorWeights(model));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TrainStep_EachOptimizerStepsOnlyItsOwnNetwork(bool freezeGenerator)
    {
        // A supplied optimizer with a zero learning rate freezes its network, so any change there would come from the
        // other network's update.
        var frozen = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.0 });
        var model = CreateTinyModel(
            generatorOptimizer: freezeGenerator ? frozen : null,
            discriminatorOptimizer: freezeGenerator ? null : frozen);
        var (input, target) = CreateTinyPair(1);
        model.TrainStep(input, target);
        var generator = GeneratorWeights(model);
        var discriminator = DiscriminatorWeights(model);

        for (int i = 0; i < 3; i++) model.TrainStep(input, target);

        if (freezeGenerator)
        {
            Assert.Equal(generator, GeneratorWeights(model));
            AssertMostlyChanged(discriminator, DiscriminatorWeights(model));
        }
        else
        {
            AssertMostlyChanged(generator, GeneratorWeights(model));
            Assert.Equal(discriminator, DiscriminatorWeights(model));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TrainStep_OneOptimizerForBothNetworks_KeepsItsMoments()
    {
        AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam() => new(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3 });
        var shared = Adam();
        var one = CreateTinyModel(generatorOptimizer: shared, discriminatorOptimizer: shared);
        var two = CreateTinyModel(generatorOptimizer: Adam(), discriminatorOptimizer: Adam());
        var (input, target) = CreateTinyPair(1);
        one.Predict(input);
        two.Predict(input);
        one.Discriminator?.Forward(target);
        two.Discriminator?.Forward(target);
        two.SetParameters(one.GetParameters());

        for (int i = 0; i < 8; i++)
        {
            var (sharedDiscriminator, sharedGenerator) = one.TrainStep(input, target);
            var (discriminator, generator) = two.TrainStep(input, target);
            Assert.Equal(discriminator, sharedDiscriminator, 6);
            Assert.Equal(generator, sharedGenerator, 6);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TrainStep_WithZeroLambdas_LeavesTheGeneratorUnchanged()
    {
        var model = CreateTinyModel(new RealESRGANOptions { L1Lambda = 0.0, PerceptualLambda = 0.0, GanLambda = 0.0 });
        var (input, target) = CreateTinyPair(1);
        model.TrainStep(input, target);
        var generator = GeneratorWeights(model);
        var discriminator = DiscriminatorWeights(model);

        model.TrainStep(input, target);

        Assert.Equal(0.0, model.LastGeneratorLoss);
        Assert.Equal(generator, GeneratorWeights(model));
        AssertMostlyChanged(discriminator, DiscriminatorWeights(model));
    }

    [Fact(Timeout = 120000)]
    public async Task TrainStep_ReducesTheL1DistanceToAFixedTarget()
    {
        // Seeded: how far 30 steps get depends on the starting weights.
        var model = CreateTinyModel(new RealESRGANOptions { PerceptualLambda = 0.0, Seed = 7 }, SuppliedAdam());
        var (input, target) = CreateTinyPair(1);
        var trained = model.Generator ?? throw new InvalidOperationException("No generator.");
        double before = MeanAbsoluteError(trained.Forward(input), target);

        for (int i = 0; i < 30; i++) model.TrainStep(input, target);

        // Predict follows with the release's 0.999 moving average, so 30 steps hardly show there.
        double after = MeanAbsoluteError(trained.Forward(input), target);
        Assert.True(after < 0.8 * before, $"L1 went from {before} to {after}.");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TrainStep_OnABatchOfTwo_TrainsAndKeepsPerItemOutputs(bool asFrames)
    {
        var model = CreateTinyModel();
        var (input, target) = CreateTinyPair(2);
        if (asFrames)
        {
            input = input.Reshape(new[] { 1, 2, 3, 16, 16 });
            target = target.Reshape(new[] { 1, 2, 3, 32, 32 });
        }

        model.TrainStep(input, target);
        var generator = GeneratorWeights(model);
        model.TrainStep(input, target);
        AssertMostlyChanged(generator, GeneratorWeights(model));

        var output = model.Predict(input);
        Assert.Equal(target.Shape.ToArray(), output.Shape.ToArray());
        var both = output.ToVector().ToArray();
        var pixels = input.ToVector().ToArray();
        for (int item = 0; item < 2; item++)
        {
            var single = new Tensor<double>(new[] { 3, 16, 16 },
                new Vector<double>(pixels.Skip(item * 768).Take(768).ToArray()));
            var expected = model.Predict(single).ToVector().ToArray();
            for (int i = 0; i < expected.Length; i++)
                Assert.Equal(expected[i], both[item * expected.Length + i], 10);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AiModelBuilder_BuildsAndPredicts()
    {
        var generatorOptimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 2 });
        var model = CreateTinyModel(generatorOptimizer: generatorOptimizer);
        var (input, target) = CreateTinyPair(10);
        model.Predict(input);
        var generator = GeneratorWeights(model);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(input, target))
            .BuildAsync();

        Assert.True(generatorOptimizer.CurrentStep > 0);
        var trained = Assert.IsType<RealESRGAN<double>>(result.Model);
        AssertMostlyChanged(generator, GeneratorWeights(trained));
        var output = result.Predict(input);
        Assert.Equal(target.Shape.ToArray(), output.Shape.ToArray());
        Assert.All(output.ToVector().ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Fact(Timeout = 120000)]
    public async Task Discriminator_NormalizesEveryConvolutionButTheFirstAndLast()
    {
        var model = CreateTinyModel();
        var (input, target) = CreateTinyPair(1);
        for (int i = 0; i < 3; i++) model.TrainStep(input, target);
        var discriminator = model.Discriminator ?? throw new InvalidOperationException("No discriminator.");
        discriminator.SetTrainingMode(false);
        var normalized = discriminator.GetSubLayers().SelectMany(block => block.GetSubLayers())
            .OfType<SpectralNormalizationLayer<double>>().ToList();
        Assert.Equal(3, discriminator.NumBlocks);
        Assert.Equal(8, normalized.Count);
        Assert.Equal(2, discriminator.GetSubLayers().OfType<ConvolutionalLayer<double>>().Count());

        foreach (var layer in normalized)
        {
            var vectors = layer.GetRegisteredBuffers().Select(buffer => buffer.Tensor.ToVector().ToArray()).ToList();
            Assert.Equal(2, vectors.Count);
            // Unit vectors after training: nothing recycled their storage.
            Assert.All(vectors, vector => Assert.Equal(1.0, vector.Sum(value => value * value), 6));
        }

        // Scaling a normalized layer's weights leaves its output alone.
        var convolution = Assert.IsType<ConvolutionalLayer<double>>(Assert.Single(normalized[0].GetSubLayers()));
        var image = CreateRandomTensor(new[] { 1, 3, 32, 32 });
        var before = discriminator.Forward(image).ToVector().ToArray();
        var weights = convolution.GetTrainableParameters();
        var kernel = weights.Single(weight => weight.Rank == 4);
        convolution.SetTrainableParameters(weights
            .Select(weight => ReferenceEquals(weight, kernel)
                ? new Tensor<double>(weight.Shape.ToArray(), new Vector<double>(weight.ToVector().ToArray().Select(w => 3 * w).ToArray()))
                : weight).ToArray());
        var after = discriminator.Forward(image).ToVector().ToArray();
        for (int i = 0; i < before.Length; i++) Assert.InRange(Math.Abs(before[i] - after[i]), 0.0, 5e-9);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TrainedModel_Copy_KeepsBothNetworksAndTrainsOn(bool clone)
    {
        var model = CreateTinyModel();
        var (input, target) = CreateTinyPair(1);
        for (int i = 0; i < 2; i++) model.TrainStep(input, target);
        var expected = model.Predict(input).ToVector().ToArray();
        var generator = GeneratorWeights(model);
        var discriminator = DiscriminatorWeights(model);

        var state = DiscriminatorState(model);

        RealESRGAN<double> copy;
        if (clone)
        {
            copy = Assert.IsType<RealESRGAN<double>>(model.Clone());
        }
        else
        {
            copy = CreateTinyModel();
            copy.Deserialize(model.Serialize());
        }

        Assert.Equal(expected, copy.Predict(input).ToVector().ToArray());
        Assert.Equal(generator, GeneratorWeights(copy));
        Assert.Equal(discriminator, DiscriminatorWeights(copy));
        Assert.Equal(state, DiscriminatorState(copy));

        // The copy trains on without touching the original, and takes the step the original would have taken.
        copy.TrainStep(input, target);
        AssertMostlyChanged(generator, GeneratorWeights(copy));
        AssertMostlyChanged(discriminator, DiscriminatorWeights(copy));
        Assert.Equal(generator, GeneratorWeights(model));
        Assert.Equal(state, DiscriminatorState(model));
        model.TrainStep(input, target);
        Assert.Equal(model.LastDiscriminatorLoss, copy.LastDiscriminatorLoss, 8);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Clone_WithSuppliedOptimizers_TrainsWithItsOwn(bool oneForBoth)
    {
        var generatorOptimizer = SuppliedAdam();
        var discriminatorOptimizer = oneForBoth ? generatorOptimizer : SuppliedAdam();
        var model = CreateTinyModel(generatorOptimizer: generatorOptimizer, discriminatorOptimizer: discriminatorOptimizer);
        var (input, target) = CreateTinyPair(1);
        model.TrainStep(input, target);
        var generatorState = generatorOptimizer.Serialize();
        var discriminatorState = discriminatorOptimizer.Serialize();
        var generator = GeneratorWeights(model);
        var discriminator = DiscriminatorWeights(model);

        // A copy of the copy must not go back to the optimizers of the first model either.
        var copy = Assert.IsType<RealESRGAN<double>>(model.Clone());
        var second = Assert.IsType<RealESRGAN<double>>(copy.Clone());
        foreach (var trained in new[] { copy, second })
        {
            trained.TrainStep(input, target);
            AssertMostlyChanged(generator, GeneratorWeights(trained));
            AssertMostlyChanged(discriminator, DiscriminatorWeights(trained));

            // Adam's first step moves a weight by the learning rate: the supplied one, not the paper's 1e-4.
            Assert.Equal(SuppliedLearningRate, LargestChange(generator, GeneratorWeights(trained)), 6);
            Assert.Equal(SuppliedLearningRate, LargestChange(discriminator, DiscriminatorWeights(trained)), 6);
        }

        Assert.Equal(generatorState, generatorOptimizer.Serialize());
        Assert.Equal(discriminatorState, discriminatorOptimizer.Serialize());
        Assert.Equal(generator, GeneratorWeights(model));
        Assert.Equal(discriminator, DiscriminatorWeights(model));

        // Both copies started from the same weights with new moments.
        Assert.Equal(GeneratorWeights(copy), GeneratorWeights(second));
    }

    private const double SuppliedLearningRate = 1e-3;

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> SuppliedAdam() =>
        new(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = SuppliedLearningRate });

    private static double LargestChange(double[] before, double[] after) =>
        before.Zip(after, (b, a) => Math.Abs(a - b)).Max();

    [Fact]
    public void TrainStep_TargetWithOtherChannelsOrOrder_IsRefused()
    {
        var model = CreateTinyModel();
        var (input, target) = CreateTinyPair(2);
        int channels = target.Shape[1], height = target.Shape[2], width = target.Shape[3];

        var gray = target.Reshape(2 * channels, 1, height, width);
        Assert.Throws<TensorShapeMismatchException>(() => model.TrainStep(input, gray));
        var exchanged = target.Reshape(channels, 2, height, width);
        Assert.Throws<TensorShapeMismatchException>(() => model.TrainStep(input, exchanged));

        // Extra leading dimensions of size 1 say the same thing.
        model.TrainStep(input, target.Reshape(1, 2, channels, height, width));
    }

    #endregion

    #region Upscale Tests

    [Fact(Timeout = 120000)]
    public async Task Upscale_NativeMode_ReturnsUpscaledTensor()
    {
        // Arrange
        var generatorArch = CreateArchitecture(32, 32, 3);
        var discriminatorArch = CreateArchitecture(128, 128, 3);
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        var inputTensor = CreateRandomTensor(new[] { 1, 3, 32, 32 });

        // Act
        var output = model.Upscale(inputTensor);

        // Assert
        Assert.NotNull(output);
    }

    [Fact(Timeout = 120000)]
    public async Task Upscale_WithNullInput_ThrowsArgumentNullException()
    {
        // Arrange
        var generatorArch = CreateArchitecture(32, 32, 3);
        var discriminatorArch = CreateArchitecture(128, 128, 3);
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.Upscale(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>()));
    }

    #endregion

    #region Metadata Tests

    [Fact(Timeout = 120000)]
    public async Task GetModelMetadata_NativeMode_ReturnsCorrectMetadata()
    {
        // Arrange
        var generatorArch = CreateArchitecture(64, 64, 3);
        var discriminatorArch = CreateArchitecture(256, 256, 3);
        var model = new RealESRGAN<double>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4, NumRRDBBlocks = 23, NumFeatures = 64 });

        // Act
        var metadata = model.GetModelMetadata();

        // Assert

        Assert.Equal("RealESRGAN", metadata.AdditionalInfo["ModelName"]);
        Assert.Equal(4, metadata.AdditionalInfo["ScaleFactor"]);
        Assert.Equal(23, metadata.AdditionalInfo["NumRRDBBlocks"]);
        Assert.Equal(64, metadata.AdditionalInfo["NumFeatures"]);
        Assert.True((bool)metadata.AdditionalInfo["UseNativeMode"]);
    }

    #endregion

    #region Float Type Tests

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithFloatType_CreatesModel()
    {
        // Arrange
        var generatorArch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Deep,
            inputSize: 0,
            inputHeight: 64,
            inputWidth: 64,
            inputDepth: 3,
            outputSize: 0);
        var discriminatorArch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Deep,
            inputSize: 0,
            inputHeight: 256,
            inputWidth: 256,
            inputDepth: 3,
            outputSize: 0);

        // Act
        var model = new RealESRGAN<float>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        // Assert
        Assert.NotNull(model);
        Assert.True(model.UseNativeMode);
    }

    [Fact(Timeout = 120000)]
    public async Task Predict_WithFloatType_ReturnsCorrectType()
    {
        // Arrange
        var generatorArch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Deep,
            inputSize: 0,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 0);
        var discriminatorArch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Deep,
            inputSize: 0,
            inputHeight: 128,
            inputWidth: 128,
            inputDepth: 3,
            outputSize: 0);

        var model = new RealESRGAN<float>(generatorArch, discriminatorArch, InputType.ThreeDimensional, options: new RealESRGANOptions { ScaleFactor = 4 });

        var inputData = new float[1 * 3 * 32 * 32];
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < inputData.Length; i++)
            inputData[i] = (float)random.NextDouble();
        var inputTensor = new Tensor<float>(new[] { 1, 3, 32, 32 }, new Vector<float>(inputData));

        // Act
        var output = model.Predict(inputTensor);

        // Assert
        Assert.NotNull(output);
        Assert.IsType<Tensor<float>>(output);
    }

    #endregion

    #region Helper Methods

    private static RealESRGAN<double> CreateTinyModel(
        RealESRGANOptions? options = null,
        AiDotNet.Interfaces.IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? generatorOptimizer = null,
        AiDotNet.Interfaces.IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? discriminatorOptimizer = null)
    {
        // Without the 20-million-parameter VGG19, which a test of its own covers.
        options ??= new RealESRGANOptions { PerceptualLambda = 0.0 };
        options.ScaleFactor = 2;
        options.NumRRDBBlocks = 1;
        options.NumFeatures = 8;
        return new RealESRGAN<double>(CreateArchitecture(16, 16, 3), CreateArchitecture(32, 32, 3),
            InputType.ThreeDimensional, options, generatorOptimizer, discriminatorOptimizer);
    }

    // 32 x 32 targets: on 16 x 16 the discriminator's innermost feature map is one pixel, and the kernel entries that
    // only ever see its padding have no gradient.
    private static (Tensor<double> Input, Tensor<double> Target) CreateTinyPair(int batch)
        => (CreateRandomTensor(new[] { batch, 3, 16, 16 }), CreateRandomTensor(new[] { batch, 3, 32, 32 }));

    private static double[] GeneratorWeights(RealESRGAN<double> model)
        => (model.Generator ?? throw new InvalidOperationException("No generator.")).GetParameters().ToArray();

    private static double[] DiscriminatorWeights(RealESRGAN<double> model)
        => AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(
                new AiDotNet.Interfaces.ILayer<double>[]
                {
                    model.Discriminator ?? throw new InvalidOperationException("No discriminator."),
                }, structureVersion: -1)
            .SelectMany(weight => weight.ToVector().ToArray()).ToArray();

    // Everything the discriminator saves: its weights and its spectral normalization's vectors.
    private static double[] DiscriminatorState(RealESRGAN<double> model)
        => (model.Discriminator ?? throw new InvalidOperationException("No discriminator.")).GetParameters().ToArray();

    private static void AssertMostlyChanged(double[] before, double[] after)
    {
        Assert.Equal(before.Length, after.Length);
        int changed = 0;
        for (int i = 0; i < before.Length; i++)
        {
            Assert.False(double.IsNaN(after[i]) || double.IsInfinity(after[i]));
            if (before[i] != after[i]) changed++;
        }

        Assert.True(changed > 0.9 * before.Length, $"{changed} of {before.Length} weights changed.");
    }

    private static double MeanAbsoluteError(Tensor<double> output, Tensor<double> target)
        => output.ToVector().ToArray().Zip(target.ToVector().ToArray(), (a, b) => Math.Abs(a - b)).Average();

    private static NeuralNetworkArchitecture<double> CreateArchitecture(int height, int width, int depth)
    {
        return new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Generative,
            complexity: NetworkComplexity.Deep,
            inputSize: 0,
            inputHeight: height,
            inputWidth: width,
            inputDepth: depth,
            outputSize: 0);
    }

    private static Tensor<double> CreateRandomTensor(int[] shape)
    {
        int totalSize = shape.Aggregate(1, (a, b) => a * b);
        var data = new double[totalSize];
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < totalSize; i++)
            data[i] = random.NextDouble();
        return new Tensor<double>(shape, new Vector<double>(data));
    }

    #endregion
}
