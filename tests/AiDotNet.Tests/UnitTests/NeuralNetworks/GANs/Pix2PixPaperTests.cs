using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.GANs.ImageTranslationReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// pix2pix against the authors' implementation in double precision: images, scores, losses and weights over two training
/// steps for four configurations, and what the options promise.
/// </summary>
[Collection("NonParallelIntegration")]
public class Pix2PixPaperTests
{
    private const string ReferenceFile = "pix2pix_reference.json";

    private static Pix2PixOptions Small() => new()
    {
        ImageHeight = 32, ImageWidth = 32, UNetDepth = 5, GeneratorChannels = 2, DiscriminatorChannels = 2, DiscriminatorLayers = 1,
    };

    [Fact]
    public void InvalidArchitecturesAndNonFiniteWeights_AreRejectedBeforeTraining()
    {
        var options = Small();
        options.Generator = ImageTranslationGeneratorType.ResNet;
        options.ImageWidth = 18;
        Assert.Throws<ArgumentException>(() => options.Validate());
        options.ImageWidth = 32;
        options.Generator = (ImageTranslationGeneratorType)42;
        Assert.Throws<ArgumentException>(() => options.Validate());
        Assert.Throws<ArgumentException>(() => new BigGANOptions { GeneratorOrthogonalPenalty = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new DCGANOptions { WeightDecay = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new ProgressiveGANOptions { DriftPenalty = double.PositiveInfinity }.Validate());
    }

    [Fact(Timeout = 120000)]
    public async Task TrainingModePrediction_RecordsTheInputGradient()
    {
        await Task.Yield();
        using var model = new Pix2Pix<double>(Small());
        var image = Random(3, 2, 3, 32, 32);
        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var translated = model.PredictWithGradients(image);
        var sum = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.ReduceSum(translated, new[] { 0, 1, 2, 3 }, keepDims: false);
        var gradients = tape.ComputeGradients(sum, new[] { image });
        Assert.True(gradients.ContainsKey(image));
        Assert.Equal(image.Shape.ToArray(), gradients[image].Shape.ToArray());
    }

    [Theory(Timeout = 300000)]
    [InlineData("published")]
    [InlineData("resnet_instance_pixel_lsgan")]
    [InlineData("resnet_batch_replicate_wasserstein")]
    [InlineData("unet_none_three_layers")]
    public async Task TrainingAndPrediction_MatchTheAuthorsCode(string configuration)
    {
        await Task.Yield();
        var reference = Load(ReferenceFile, configuration);
        var options = Configure(new Pix2PixOptions(), reference);
        var model = new Pix2Pix<double>(options);
        SetWeights(model.Generator, reference.GetProperty("before").GetProperty("G"));
        SetWeights(model.Discriminator, reference.GetProperty("before").GetProperty("D"));

        foreach (var step in reference.GetProperty("steps").EnumerateArray())
        {
            var (discriminatorLoss, generatorLoss, l1) = model.TrainStep(
                Images(step.GetProperty("a"), 2, options.InputChannels, options), Images(step.GetProperty("b"), 2, options.OutputChannels, options));
            Assert.Equal(step.GetProperty("lossD").GetDouble(), discriminatorLoss, 8);
            Assert.Equal(step.GetProperty("lossG").GetDouble(), generatorLoss, 7);
            Assert.Equal(step.GetProperty("l1").GetDouble(), l1, 8);
            AssertClose(Values(step.GetProperty("after").GetProperty("D")), TrainableWeights(model.Discriminator), "discriminator weights");
            AssertClose(Values(step.GetProperty("after").GetProperty("G")), TrainableWeights(model.Generator), "generator weights");
        }

        var image = Images(reference.GetProperty("image"), 1, options.InputChannels, options);
        AssertClose(Values(reference.GetProperty("training")), model.Predict(image).ToArray(), "prediction with the image's own statistics");
        options.EvaluationMode = true;
        AssertClose(Values(reference.GetProperty("evaluation")), model.Predict(image).ToArray(), "prediction in evaluation mode");
        AssertClose(Values(reference.GetProperty("scores")),
            model.Discriminator.Predict(Images(reference.GetProperty("judged"), 1, options.InputChannels + options.OutputChannels, options)).ToArray(),
            "discriminator scores");
        AssertSchedule(model.Generator, options, reference.GetProperty("rates"));
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreThePublishedNetworks()
    {
        await Task.Yield();
        var options = new Pix2PixOptions();
        Assert.Equal(ImageTranslationGeneratorType.UNet, options.Generator);
        Assert.Equal(ImageTranslationNormalization.Batch, options.Normalization);
        Assert.Equal(AdversarialLossType.Vanilla, options.AdversarialLoss);
        Assert.Equal(0.5, options.DropoutRate);
        Assert.Equal(100.0, options.L1Lambda);
        var model = new Pix2Pix<float>(options);
        // The parameter counts networks.py prints for unet_256 and the 70x70 PatchGAN on RGB pairs.
        model.Generator.MaterializeParameters();
        model.Discriminator.MaterializeParameters();
        Assert.Equal(54_413_955L, model.Generator.TrainableParameterCount);
        Assert.Equal(2_768_705L, model.Discriminator.TrainableParameterCount);
    }

    [Fact(Timeout = 120000)]
    public async Task Dropout_DrawsNewNoisePerPrediction_UnlessInEvaluationMode()
    {
        await Task.Yield();
        var options = Small();
        options.UNetDepth = 6; // The first decoder dropout appears at depth six.
        options.ImageHeight = options.ImageWidth = 64;
        var model = new Pix2Pix<double>(options);
        var image = Random(3, 1, 3, 64, 64);
        model.Generator.SetTrainingMode(false);
        var statistics = model.Generator.GetParameters().ToArray();
        Assert.NotEqual(model.Predict(image).ToArray(), model.Predict(image).ToArray());
        Assert.False(model.Generator.IsTrainingMode);

        options.EvaluationMode = true;
        var first = model.Predict(image).ToArray();
        options.EvaluationMode = false;
        model.Predict(image);
        options.EvaluationMode = true;
        // Predictions with the image's own statistics leave the gathered ones alone.
        Assert.Equal(first, model.Predict(image).ToArray());
        Assert.Equal(statistics, model.Generator.GetParameters().ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(ImageTranslationInitialization.Normal)]
    [InlineData(ImageTranslationInitialization.Xavier)]
    [InlineData(ImageTranslationInitialization.Kaiming)]
    [InlineData(ImageTranslationInitialization.Orthogonal)]
    public async Task Initialization_HasTheOfficialSpread(ImageTranslationInitialization initialization)
    {
        await Task.Yield();
        // One 1x1 convolution of a PixelGAN from 64 to 128 channels: fan-in 64, fan-out 128, 8,192 weights.
        var options = Small();
        options.Discriminator = ImageTranslationDiscriminatorType.Pixel;
        options.DiscriminatorChannels = 64;
        options.Normalization = ImageTranslationNormalization.None;
        options.Initialization = initialization;
        options.InitializationGain = 0.5;
        var model = new Pix2Pix<double>(options);
        model.Discriminator.MaterializeParameters();
        int first = (options.InputChannels + options.OutputChannels) * 64 + 64;
        var weights = model.Discriminator.GetParameters().ToArray().Skip(first).Take(64 * 128).ToArray();
        double spread = Math.Sqrt(weights.Average(w => w * w));
        double expected = initialization switch
        {
            ImageTranslationInitialization.Normal => 0.5,
            ImageTranslationInitialization.Xavier => 0.5 * Math.Sqrt(2.0 / 192),
            ImageTranslationInitialization.Kaiming => Math.Sqrt(2.0 / 64),
            // 64 orthonormal columns of length 128, scaled by the gain.
            _ => 0.5 / Math.Sqrt(128),
        };
        Assert.InRange(spread / expected, 0.95, 1.05);
    }

    [Fact(Timeout = 300000)]
    public async Task SavedLoadedAndClonedModels_PredictTheSame()
    {
        await Task.Yield();
        var options = Small();
        options.EvaluationMode = true;
        options.OutputChannels = 1;
        var model = new Pix2Pix<double>(options);
        model.TrainStep(Random(5, 2, 3, 32, 32), Random(6, 2, 1, 32, 32));
        var image = Random(7, 1, 3, 32, 32);
        var expected = model.Predict(image).ToArray();

        var clone = model.Clone();
        Assert.Equal(expected, clone.Predict(image).ToArray());

        var otherOptions = Small();
        otherOptions.EvaluationMode = true;
        otherOptions.OutputChannels = 1;
        var loaded = new Pix2Pix<double>(otherOptions);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(image).ToArray());

        model.TrainStep(Random(8, 2, 3, 32, 32), Random(9, 2, 1, 32, 32));
        Assert.Equal(expected, clone.Predict(image).ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task Facade_TrainsAndReloadsWithTheSamePredictions()
    {
        await Task.Yield();
        var options = Small();
        options.EvaluationMode = true;
        var sources = Random(11, 10, 3, 32, 32);
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new Pix2Pix<double>(options))
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, BatchSize = 5 }))
            .Build(sources, Random(12, 10, 3, 32, 32));
        var image = Random(13, 1, 3, 32, 32);
        var expected = result.Predict(image).ToArray();
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aidn");
        try
        {
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            builder.SaveModel(result, path);
            var loaded = builder.LoadModel(path);
            Assert.Equal(expected, loaded.Predict(image).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void PredictWithGradients_UsesBatchStatisticsWithoutUpdatingThem()
    {
        var model = new Pix2Pix<double>(Small());
        model.Generator.SetTrainingMode(false);
        var norms = model.Generator.Layers[0].GetSubLayers().OfType<BatchNormalizationLayer<double>>().ToArray();
        Assert.NotEmpty(norms);
        double[] Statistics() => norms.SelectMany(n => n.GetRunningMean().ToArray().Concat(n.GetRunningVariance().ToArray())).ToArray();
        var before = Statistics();
        var input = Random(1, 2, 3, 32, 32);
        using var tape = new GradientTape<double>();
        var translated = model.PredictWithGradients(input);
        var total = AiDotNetEngine.Current.ReduceSum(translated, [0, 1, 2, 3], keepDims: false);
        var gradient = tape.ComputeGradients(total, new[] { input })[input].ToArray();
        Assert.Contains(gradient, value => value != 0 && !double.IsInfinity(value) && !double.IsNaN(value));
        Assert.Equal(before, Statistics());
        Assert.False(model.Generator.IsTrainingMode);
    }

    [Fact(Timeout = 120000)]
    public async Task GeneratorWarmup_PreservesTheTrainingCriticsRunningStatistics()
    {
        await Task.Yield();
        var model = new Pix2Pix<double>(Small());
        var generator = model.Generator;
        var critic = model.Discriminator;
        generator.SetTrainingMode(true);
        critic.SetTrainingMode(true);
        var norm = Assert.Single(critic.Layers[0].GetSubLayers().OfType<BatchNormalizationLayer<double>>());
        var before = norm.GetRunningVariance().ToArray();
        double[]? afterWarmup = null;
        generator.AfterShapeWarmupForward = () => afterWarmup = norm.GetRunningVariance().ToArray();
        var engine = AiDotNetEngine.Current;
        generator.TrainCustomTapeStep(Random(1, 2, 3, 32, 32), new Tensor<double>([1]), source =>
        {
            var generated = generator.ForwardForTraining(source);
            var pairs = engine.TensorConcatenate(new[] { source, generated }, axis: 1);
            return critic.ForwardForTraining(pairs);
        }, (scores, _) => engine.ReduceMean(scores, [0, 1, 2, 3], keepDims: false));
        Assert.NotNull(afterWarmup);
        Assert.Equal(before, afterWarmup);
        Assert.NotEqual(before, norm.GetRunningVariance().ToArray());
    }

    [Theory]
    [InlineData(18, 20)]
    [InlineData(20, 18)]
    public void ResNet_RequiresBothDimensionsToBeDivisibleByFour(int height, int width)
    {
        var paired = new Pix2PixOptions { Generator = ImageTranslationGeneratorType.ResNet, ImageHeight = height, ImageWidth = width };
        var unpaired = new CycleGANOptions { ImageHeight = height, ImageWidth = width };
        Assert.ThrowsAny<ArgumentException>(paired.Validate);
        Assert.ThrowsAny<ArgumentException>(unpaired.Validate);
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(0.0)]
    [InlineData(1.0)]
    public void FiniteClipSettingsFollowTheBaseContract(double threshold)
    {
        new Pix2PixOptions { MaxGradNorm = threshold }.Validate();
        new CycleGANOptions { MaxGradNorm = threshold }.Validate();
        new BigGANOptions { MaxGradNorm = threshold }.Validate();
        new ProgressiveGANOptions { MaxGradNorm = threshold }.Validate();
    }

    [Fact]
    public void SettingsOutOfRange_AreRefused()
    {
        foreach (Action<Pix2PixOptions> change in new Action<Pix2PixOptions>[]
        {
            o => o.Generator = (ImageTranslationGeneratorType)99, o => o.ResidualPadding = (ImageTranslationPadding)99,
            o => o.Discriminator = (ImageTranslationDiscriminatorType)99, o => o.Normalization = (ImageTranslationNormalization)99,
            o => o.Initialization = (ImageTranslationInitialization)99, o => o.AdversarialLoss = (AdversarialLossType)99,
            o => o.L1Lambda = -1, o => o.ImageHeight = 30, o => o.UNetDepth = 4, o => o.DropoutRate = 1, o => o.DiscriminatorLayers = 6,
            o => o.InitializationGain = 0, o => o.Beta1 = 1, o => o.DecayEpochs = -1, o => o.MaxGradNorm = double.NegativeInfinity, o => o.InputChannels = 0,
        })
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => new Pix2Pix<double>(options));
        }
    }
}
