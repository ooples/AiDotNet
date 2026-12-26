using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.Video;

/// <summary>
/// RealESRGAN against the authors' release: xinntao/Real-ESRGAN realesrgan/archs/discriminator_arch.py,
/// realesrgan/models/realesrgan_model.py, realesrgan/utils.py, options/train_realesrgan_x4plus.yml, and BasicSR's
/// basicsr/archs/rrdbnet_arch.py.
/// </summary>
public class RealESRGANReleaseTests
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static Tensor<double> Image(int seed, params int[] shape)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        return new Tensor<double>(shape, new Vector<double>(
            Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => random.NextDouble()).ToArray()));
    }

    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Generative, complexity: NetworkComplexity.Deep,
        inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 0);

    private static RealESRGAN<double> Small(int scale = 2, double l1 = 1, double perceptual = 0, double gan = 0.1, double generatorRate = 1e-3)
        => new(Architecture(16), Architecture(16 * scale), InputType.ThreeDimensional,
            new RealESRGANOptions
            {
                ScaleFactor = scale, NumRRDBBlocks = 1, NumFeatures = 8,
                L1Lambda = l1, PerceptualLambda = perceptual, GanLambda = gan,
            },
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = generatorRate }));

    private static RRDBNetGenerator<double> GeneratorOf(RealESRGAN<double> model)
        => model.Generator ?? throw new InvalidOperationException("No generator.");

    private static UNetDiscriminator<double> DiscriminatorOf(RealESRGAN<double> model)
        => model.Discriminator ?? throw new InvalidOperationException("No discriminator.");

    private static IReadOnlyList<Tensor<double>> Weights(ILayer<double> layer)
        => TapeTrainingStep<double>.CollectParameters(new[] { layer }, structureVersion: -1);

    private static double LargestDifference(Tensor<double> a, Tensor<double> b)
        => a.ToArray().Zip(b.ToArray(), (x, y) => Math.Abs(x - y)).Max();

    [Fact]
    public void Discriminator_HasTheReleasesConvolutions()
    {
        var discriminator = new UNetDiscriminator<double>();
        discriminator.ResolveFromShape(new[] { 3, 16, 16 });
        var expected = new[]
        {
            "64,3,3,3", "64", "128,64,4,4", "256,128,4,4", "512,256,4,4", "256,512,3,3", "128,256,3,3", "64,128,3,3",
            "64,64,3,3", "64,64,3,3", "1,64,3,3", "1",
        };
        Assert.Equal(expected.OrderBy(shape => shape, StringComparer.Ordinal),
            Weights(discriminator).Select(weight => string.Join(",", weight.Shape.ToArray())).OrderBy(shape => shape, StringComparer.Ordinal));
        Assert.Equal(new[] { 2, 1, 16, 16 }, discriminator.Forward(Image(1, 2, 3, 16, 16)).Shape.ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UpBlock_InterpolatesBilinearlyAndAddsTheSkip(bool batched)
    {
        var block = new UNetUpBlock<double>(4, 4);
        var input = batched ? Image(1, 2, 6, 5, 5) : Image(1, 6, 5, 5);
        var skip = batched ? Image(2, 2, 4, 10, 10) : Image(2, 4, 10, 10);
        // The first training forward refines the random spectral vectors, which evaluation then keeps.
        block.SetTrainingMode(true);
        block.Forward(input, skip);
        block.SetTrainingMode(false);

        var without = block.Forward(input, null);
        Assert.True(LargestDifference(block.Forward(input, skip), Engine.TensorAdd(without, skip)) < 1e-12);

        // A linear ramp stays linear between the pixel centres under bilinear interpolation, and steps under nearest: with
        // every weight on the centre of one channel the output shows the upsampled channel itself, up to one factor.
        var kernel = Weights(block).Single();
        kernel.Data.Span.Clear();
        for (int channel = 0; channel < 4; channel++) kernel[channel, channel, 1, 1] = 1;
        var ramp = new Tensor<double>(new[] { 1, 6, 5, 5 });
        for (int channel = 0; channel < 6; channel++)
            for (int y = 0; y < 5; y++)
                for (int x = 0; x < 5; x++) ramp[0, channel, y, x] = 1 + x;
        var upsampled = block.Forward(ramp, null);
        double step = upsampled[0, 0, 4, 3] - upsampled[0, 0, 4, 2];
        Assert.True(Math.Abs(step) > 1e-9);
        for (int x = 1; x < 8; x++) Assert.Equal(step, upsampled[0, 0, 4, x + 1] - upsampled[0, 0, 4, x], 10);
    }

    [Fact]
    public void UpBlock_BackwardWithSkip_GivesTheGradients()
    {
        var block = new UNetUpBlock<double>(2, 2);
        block.SetTrainingMode(true);
        var input = Image(1, 1, 3, 3, 3);
        var skip = Image(2, 1, 2, 6, 6);
        var output = block.Forward(input, skip);
        var direction = Image(3, output.Shape.ToArray());
        var (mainGrad, skipGrad) = block.BackwardWithSkip(direction);
        Assert.Equal(direction.ToArray(), skipGrad.ToArray());

        block.SetTrainingMode(false);
        double Objective(Tensor<double> x) => block.Forward(x, skip).ToArray().Zip(direction.ToArray(), (a, b) => a * b).Sum();
        foreach (int i in new[] { 0, 7, 13, 26 })
        {
            var up = input.Clone();
            var down = input.Clone();
            up[i] += 1e-5;
            down[i] -= 1e-5;
            Assert.Equal((Objective(up) - Objective(down)) / 2e-5, mainGrad[i], 5);
        }
    }

    // RrdbNetBlock is the port of the same file that RealESRGANVideo uses.
    [Theory]
    [InlineData(4, 1)]
    [InlineData(2, 2)]
    [InlineData(1, 4)]
    public void Generator_IsBasicSrsRrdbNet(int scale, int unshuffle)
    {
        var generator = new RRDBNetGenerator<double>(3, 3, 8, 4, 2, scale);
        var images = Image(1, 2, 3, 8, 12);
        generator.Forward(images);
        var folded = unshuffle > 1 ? Engine.TensorPixelUnshuffle(images, unshuffle) : images;
        var layers = new List<ILayer<double>>();
        var reference = new RrdbNetBlock<double>(layers, features: 8, blocks: 2, growth: 4);
        reference.Forward(Engine, layers, folded);

        // conv_first, body, conv_body, conv_up1, conv_up2, conv_hr, conv_last.
        var convolutions = Convolutions(generator);
        var ordered = new List<ILayer<double>>();
        var subLayers = generator.GetSubLayers();
        var plain = subLayers.OfType<ConvolutionalLayer<double>>().ToList();
        Assert.Equal(6, plain.Count);
        Assert.Equal(layers.Count, convolutions.Count);
        var ups = plain.Except(new[] { plain[0], plain[1], plain[2], plain[3] }).ToList();
        ordered.Add(plain[0]);
        ordered.AddRange(subLayers.Where(layer => layer is not ConvolutionalLayer<double>).SelectMany(Convolutions));
        ordered.Add(plain[1]);
        ordered.AddRange(ups);
        ordered.Add(plain[2]);
        ordered.Add(plain[3]);
        for (int i = 0; i < layers.Count; i++) layers[i].SetParameters(ordered[i].GetParameters());

        var output = generator.Forward(images);
        Assert.Equal(new[] { 2, 3, 8 * scale, 12 * scale }, output.Shape.ToArray());
        Assert.True(LargestDifference(output, reference.Forward(Engine, layers, folded)) < 1e-10);
    }

    private static List<ILayer<double>> Convolutions(ILayer<double> layer)
        => layer is ConvolutionalLayer<double>
            ? new List<ILayer<double>> { layer }
            : ((LayerBase<double>)layer).GetSubLayers().SelectMany(Convolutions).ToList();

    [Fact]
    public void DenseBlock_StartsFromATenthOfKaiming()
    {
        var block = new ResidualDenseBlock<double>(64, 32);
        block.ResolveFromShape(new[] { 64, 8, 8 });
        var weights = Weights(block);
        var kernels = weights.Where(weight => weight.Rank == 4).OrderBy(weight => weight.Shape[1]).ToList();
        Assert.Equal(5, kernels.Count);
        foreach (var kernel in kernels)
        {
            double deviation = Math.Sqrt(kernel.ToArray().Average(value => value * value));
            Assert.InRange(deviation / (0.1 * Math.Sqrt(2.0 / (kernel.Shape[1] * 9))), 0.95, 1.05);
        }

        Assert.All(weights.Where(weight => weight.Rank == 1).SelectMany(weight => weight.ToArray()), value => Assert.Equal(0.0, value));
    }

    [Fact]
    public void GeneratorStep_ComparesWithTheSharpenedTarget()
    {
        var model = Small(gan: 0);
        var (input, target) = Pair();
        var output = GeneratorOf(model).Forward(input);
        var sharp = RealBasicVsrCore<double>.UnsharpMask(target, 0.5, 51, 10);
        double Distance(Tensor<double> to) => output.ToArray().Zip(to.ToArray(), (a, b) => Math.Abs(a - b)).Average();
        Assert.True(Math.Abs(Distance(sharp) - Distance(target)) > 1e-4, "the pair must tell the two targets apart");

        var (_, loss) = model.TrainStep(input, target);

        Assert.Equal(Distance(sharp), loss, 8);
    }

    [Fact]
    public void DiscriminatorStep_ScoresTheOutputOfTheGeneratorsStep()
    {
        // The generator of one model moves far in its step, the other's not at all. Both discriminators must see the same
        // output: the one from before the step.
        var moving = Small(generatorRate: 0.1);
        var (input, target) = Pair();
        moving.Predict(input);
        DiscriminatorOf(moving).Forward(target);
        var still = Small(generatorRate: 0);
        still.Predict(input);
        DiscriminatorOf(still).Forward(target);
        still.SetParameters(moving.GetParameters());

        var (movingLoss, _) = moving.TrainStep(input, target);
        var (stillLoss, _) = still.TrainStep(input, target);

        Assert.Equal(stillLoss, movingLoss, 10);
        Assert.True(LargestDifference(GeneratorOf(moving).Forward(input), GeneratorOf(still).Forward(input)) > 1e-3);
    }

    [Fact]
    public void Prediction_UsesTheMovingAverageFromTheUntrainedWeightsOn()
    {
        var model = Small();
        var (input, target) = Pair();
        model.Predict(input);
        var generator = GeneratorOf(model);
        var average = Weights(generator).Select(weight => weight.ToArray()).ToList();
        for (int step = 0; step < 3; step++)
        {
            model.TrainStep(input, target);
            average = Weights(generator)
                .Zip(average, (weight, kept) => weight.ToArray().Zip(kept, (now, old) => 0.999 * old + 0.001 * now).ToArray()).ToList();
        }

        var trained = generator.Forward(input);
        var predicted = model.Predict(input);
        Assert.True(LargestDifference(trained, generator.Forward(input)) == 0, "prediction must put the trained weights back");
        var copy = (RealESRGAN<double>)model.Clone();
        Assert.Equal(predicted.ToArray(), copy.Predict(input).ToArray());

        var weights = Weights(generator);
        for (int k = 0; k < weights.Count; k++) average[k].AsSpan().CopyTo(weights[k].Data.Span);
        Assert.True(LargestDifference(generator.Forward(input), predicted) < 1e-10);
        Assert.True(LargestDifference(trained, predicted) > 1e-6);
    }

    [Fact]
    public void PerceptualLoss_IsVgg19sAndLeavesItFrozen()
    {
        var model = Small(l1: 0, perceptual: 1, gan: 0);
        var (input, target) = Pair();
        model.Predict(input);
        model.TrainStep(input, target);
        var vgg = TapeTrainingStep<double>.CollectParameters(model.Layers);
        Assert.Equal(32, vgg.Count);
        var before = vgg.Select(weight => weight.ToArray()).ToList();
        var output = GeneratorOf(model).Forward(input);
        var sharp = RealBasicVsrCore<double>.UnsharpMask(target, 0.5, 51, 10);
        var reference = new Vgg19PerceptualBlock<double>(new List<ILayer<double>>());
        double expected = reference.Loss(Engine, model.Layers, output, sharp).ToArray().Single();
        var generator = Weights(GeneratorOf(model)).SelectMany(weight => weight.ToArray()).ToArray();

        var (_, loss) = model.TrainStep(input, target);

        Assert.Equal(expected, loss, 8);
        Assert.NotEqual(generator, Weights(GeneratorOf(model)).SelectMany(weight => weight.ToArray()).ToArray());
        Assert.All(before.Zip(TapeTrainingStep<double>.CollectParameters(model.Layers), (old, now) => old.SequenceEqual(now.ToArray())), Assert.True);
        Assert.Empty(Small(perceptual: 0).Layers);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void Prediction_TakesSidesTheNetworkCannotFold(int scale)
    {
        var model = Small(scale);
        var image = Image(1, 1, 3, 13, 15);
        var output = model.Predict(image);
        Assert.Equal(new[] { 1, 3, 13 * scale, 15 * scale }, output.Shape.ToArray());

        // RealESRGANer.pre_process: reflection at the bottom and right edges, cut off again afterwards.
        int height = scale == 4 ? 13 : scale == 2 ? 14 : 16, width = 16;
        if (scale == 4) width = 15;
        var padded = new Tensor<double>(new[] { 1, 3, height, width });
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    padded[0, c, y, x] = image[0, c, y < 13 ? y : 24 - y, x < 15 ? x : 28 - x];
        var full = model.Predict(padded);
        for (int y = 0; y < 13 * scale; y++)
            for (int x = 0; x < 15 * scale; x++) Assert.Equal(full[0, 1, y, x], output[0, 1, y, x], 12);
    }

    [Fact]
    public void Training_OnAnotherPixelScale_IsRefused()
    {
        var (input, target) = Pair();
        Assert.Throws<ArgumentException>(() => Small().TrainStep(input, target.Multiply(255.0)));
    }

    // The copy's schedule is its own and goes on from the step the original has reached.
    [Fact]
    public void ACopysOptimizer_HasItsOwnSchedule_AtTheSameStep()
    {
        var schedule = new StepLRScheduler(baseLearningRate: 1.0, stepSize: 2, gamma: 0.5);
        var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 3, outputSize: 1));
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { LearningRateScheduler = schedule });
        for (int step = 0; step < 5; step++) schedule.Step();
        double reached = schedule.CurrentLearningRate;

        var rebuilt = (AdamOptimizer<double, Tensor<double>, Tensor<double>>)AiDotNet.Models.CloneEngine.RebuildOptimizer(optimizer, network);
        var own = ((AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>)rebuilt.GetOptions()).LearningRateScheduler
            ?? throw new InvalidOperationException("The copy lost its schedule.");

        Assert.NotSame(schedule, own);
        Assert.Equal((5, reached), (own.CurrentStep, own.CurrentLearningRate));
        own.Step();
        Assert.Equal((5, reached), (schedule.CurrentStep, schedule.CurrentLearningRate));
    }

    /// <summary>The first call after loading may be Upscale, before anything has built the generator's weights.</summary>
    [Fact]
    public void Upscale_RightAfterLoading_UsesTheSavedAverage()
    {
        var model = Small();
        var (input, target) = Pair();
        for (int step = 0; step < 2; step++) model.TrainStep(input, target);
        var expected = model.Upscale(input).ToArray();
        Assert.NotEqual(expected, GeneratorOf(model).Forward(input).ToArray());

        var loaded = Small();
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation()) loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Upscale(input).ToArray());
    }

    [Fact]
    public void SavedAverage_WaitsForTheWeightsItBelongsTo()
    {
        var average = new ParameterAverage<double>(0.5);
        average.Restore(new Vector<double>(new[] { 1.0, 2.0, 3.0 }));
        Assert.Equal(7, average.WithAverage(new[] { new Tensor<double>(new[] { 2 }) }, () => 7));

        var weights = new Tensor<double>(new[] { 3 });
        Assert.Equal(new[] { 1.0, 2.0, 3.0 }, average.WithAverage(new[] { weights }, () => weights.ToArray()));
        Assert.Equal(new[] { 0.0, 0.0, 0.0 }, weights.ToArray());
    }

    private static (Tensor<double> Input, Tensor<double> Target) Pair() => (Image(1, 1, 3, 16, 16), Image(2, 1, 3, 32, 32));
}
