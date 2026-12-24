using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.GANs.ImageTranslationReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// CycleGAN against the authors' implementation in double precision: images, scores, losses and the weights of all four
/// networks over two training steps for three configurations, and what the options promise.
/// </summary>
[Collection("NonParallelIntegration")]
public class CycleGANPaperTests
{
    private const string ReferenceFile = "cyclegan_reference.json";

    private static CycleGANOptions Small() => new()
    {
        ImageHeight = 16, ImageWidth = 16, GeneratorChannels = 2, ResidualBlocks = 1, DiscriminatorChannels = 2, DiscriminatorLayers = 1,
    };

    [Fact]
    public void Seed_ReproducesIndependentWeightsForEachDirection()
    {
        static double[] Weights(NeuralNetworkBase<double> network)
        {
            network.MaterializeParameters();
            return network.CollectTrainableParameters().SelectMany(parameter => parameter.ToArray()).ToArray();
        }

        static double[][] Untrained(int seed)
        {
            var options = Small();
            options.Seed = seed;
            var model = new CycleGAN<double>(options);
            return [Weights(model.GeneratorAtoB), Weights(model.GeneratorBtoA),
                Weights(model.DiscriminatorA), Weights(model.DiscriminatorB)];
        }

        var first = Untrained(17);
        var other = Untrained(42);
        var repeat = Untrained(17);
        Assert.NotEqual(first[0], first[1]);
        Assert.NotEqual(first[2], first[3]);
        for (int i = 0; i < first.Length; i++)
        {
            Assert.Equal(first[i], repeat[i]);
            Assert.NotEqual(first[i], other[i]);
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData("published")]
    [InlineData("weights_no_identity")]
    [InlineData("identity_unet")]
    public async Task TrainingAndPrediction_MatchTheAuthorsCode(string configuration)
    {
        await Task.Yield();
        var reference = Load(ReferenceFile, configuration);
        var options = Configure(new CycleGANOptions { PoolSize = 0 }, reference);
        var model = new CycleGAN<double>(options);
        var networks = new[]
        {
            (Name: "G_A", Network: model.GeneratorAtoB), (Name: "G_B", Network: model.GeneratorBtoA),
            // The authors' D_A judges images of domain B, and their D_B those of domain A.
            (Name: "D_A", Network: model.DiscriminatorB), (Name: "D_B", Network: model.DiscriminatorA),
        };
        foreach (var (name, network) in networks) SetWeights(network, reference.GetProperty("before").GetProperty(name));

        foreach (var step in reference.GetProperty("steps").EnumerateArray())
        {
            var (discriminatorLoss, generatorLoss, cycle) = model.TrainStep(
                Images(step.GetProperty("a"), 2, options.InputChannels, options), Images(step.GetProperty("b"), 2, options.OutputChannels, options));
            Assert.Equal(step.GetProperty("lossG").GetDouble(), generatorLoss, 7);
            Assert.Equal(step.GetProperty("lossD").GetDouble(), discriminatorLoss, 7);
            Assert.Equal(step.GetProperty("cycle").GetDouble(), cycle, 8);
            foreach (var (name, network) in networks)
                AssertClose(Values(step.GetProperty("after").GetProperty(name)), TrainableWeights(network), name + " weights");
        }

        var image = Images(reference.GetProperty("image"), 1, options.InputChannels, options);
        AssertClose(Values(reference.GetProperty("training")), model.Predict(image).ToArray(), "prediction with the image's own statistics");
        options.EvaluationMode = true;
        AssertClose(Values(reference.GetProperty("evaluation")), model.TranslateAtoB(image).ToArray(), "prediction in evaluation mode");
        AssertClose(Values(reference.GetProperty("scores")),
            model.DiscriminatorA.Predict(Images(reference.GetProperty("judged"), 1, options.InputChannels, options)).ToArray(), "discriminator scores");
        AssertSchedule(model.GeneratorAtoB, options, reference.GetProperty("rates"));
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreThePublishedNetworks()
    {
        await Task.Yield();
        var options = new CycleGANOptions();
        Assert.Equal(ImageTranslationGeneratorType.ResNet, options.Generator);
        Assert.Equal(ImageTranslationNormalization.Instance, options.Normalization);
        Assert.Equal(AdversarialLossType.LeastSquares, options.AdversarialLoss);
        Assert.Equal(9, options.ResidualBlocks);
        Assert.Equal(10.0, options.CycleWeightA);
        Assert.Equal(10.0, options.CycleWeightB);
        Assert.Equal(0.5, options.IdentityWeight);
        Assert.Equal(50, options.PoolSize);
        var model = new CycleGAN<float>(options);
        // The parameter counts networks.py prints for resnet_9blocks and the 70x70 PatchGAN on RGB images.
        Assert.Equal(11_378_179, model.GeneratorAtoB.Architecture.Layers.Sum(layer => layer.ParameterCount));
        Assert.Equal(2_764_737, model.DiscriminatorA.Architecture.Layers.Sum(layer => layer.ParameterCount));
    }

    [Fact]
    public void ImagePool_FillsThenReturnsHalfOfTheImagesFromBefore()
    {
        var pool = new GeneratedImagePool<double>(5, new Random(4));
        for (int i = 0; i < 5; i++)
            Assert.Equal(i, pool.Query(Filled(i))[0]);
        Assert.Equal(5, pool.Count);

        int earlier = 0;
        for (int i = 5; i < 1005; i++)
            if (pool.Query(Filled(i))[0] != i) earlier++;
        Assert.InRange(earlier, 440, 560);
        Assert.Equal(5, pool.Count);

        var off = new GeneratedImagePool<double>(0, new Random(4));
        var newest = Filled(3);
        Assert.Same(newest, off.Query(newest));
    }

    private static Tensor<double> Filled(double value) => new(new[] { 1, 1, 2, 2 }, new Vector<double>(new[] { value, value, value, value }));

    [Fact(Timeout = 300000)]
    public async Task ImagePool_ChangesTheDiscriminatorsSteps()
    {
        await Task.Yield();
        double[] Train(int poolSize)
        {
            var options = Small();
            options.PoolSize = poolSize;
            options.Seed = 17;
            var model = new CycleGAN<double>(options);
            foreach (var network in new[] { model.GeneratorAtoB, model.GeneratorBtoA, model.DiscriminatorA, model.DiscriminatorB })
            {
                network.MaterializeParameters();
                var random = new Random(2);
                network.SetParameters(new Vector<double>(Enumerable.Range(0, network.GetParameters().Length).Select(_ => random.NextDouble() * 0.4 - 0.2).ToArray()));
            }

            for (int i = 0; i < 6; i++) model.Train(Random(20 + i, 1, 3, 16, 16), Random(40 + i, 1, 3, 16, 16));
            return model.DiscriminatorA.GetParameters().ToArray();
        }

        Assert.NotEqual(Train(0), Train(1));
        Assert.Equal(Train(1), Train(1));
    }

    [Fact(Timeout = 300000)]
    public async Task SavedLoadedAndClonedModels_PredictTheSameInBothDirections()
    {
        await Task.Yield();
        var model = new CycleGAN<double>(Small());
        model.TrainStep(Random(5, 2, 3, 16, 16), Random(6, 2, 3, 16, 16));
        var image = Random(7, 1, 3, 16, 16);
        var toB = model.TranslateAtoB(image).ToArray();
        var toA = model.TranslateBtoA(image).ToArray();
        Assert.Equal(toB, model.Predict(image).ToArray());

        var clone = Assert.IsType<CycleGAN<double>>(model.Clone());
        Assert.Equal(toB, clone.TranslateAtoB(image).ToArray());
        Assert.Equal(toA, clone.TranslateBtoA(image).ToArray());

        var loaded = new CycleGAN<double>(Small());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(toB, loaded.TranslateAtoB(image).ToArray());
        Assert.Equal(toA, loaded.TranslateBtoA(image).ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task Facade_TrainsBothDirections()
    {
        await Task.Yield();
        using var model = new CycleGAN<double>(Small());
        model.GeneratorAtoB.MaterializeParameters();
        model.GeneratorBtoA.MaterializeParameters();
        var beforeAtoB = TrainableWeights(model.GeneratorAtoB);
        var beforeBtoA = TrainableWeights(model.GeneratorBtoA);
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .Build(Random(11, 10, 3, 16, 16), Random(12, 10, 3, 16, 16));
        var trained = Assert.IsType<CycleGAN<double>>(result.Model);
        Assert.NotEqual(beforeAtoB, TrainableWeights(trained.GeneratorAtoB));
        Assert.NotEqual(beforeBtoA, TrainableWeights(trained.GeneratorBtoA));
        Assert.Equal(new[] { 1, 3, 16, 16 }, result.Predict(Random(13, 1, 3, 16, 16)).Shape.ToArray());
    }

    [Fact]
    public void SettingsThatDoNotFit_AreRefused()
    {
        foreach (Action<CycleGANOptions> change in new Action<CycleGANOptions>[]
        {
            o => o.CycleWeightA = -1, o => o.CycleWeightB = -1, o => o.IdentityWeight = -1, o => o.PoolSize = -1,
            // The identity loss needs domains with equally many channels.
            o => o.OutputChannels = 1,
        })
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => new CycleGAN<double>(options));
        }

        var different = Small();
        different.OutputChannels = 1;
        different.IdentityWeight = 0;
        Assert.Equal(1, new CycleGAN<double>(different).GeneratorBtoA.Architecture.InputDepth);
    }
}
