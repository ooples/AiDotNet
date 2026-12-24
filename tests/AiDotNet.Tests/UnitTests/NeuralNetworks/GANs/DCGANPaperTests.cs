using System;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.GANs.ImageTranslationReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// DCGAN against the authors' face model in double precision: losses, weights and images over two training iterations for
/// three configurations, and what the options and the training aids of the GAN base class promise.
/// </summary>
[Collection("NonParallelIntegration")]
public class DCGANPaperTests
{
    private static DCGANOptions Small() => new()
    {
        LatentSize = 6, ImageHeight = 16, ImageWidth = 16, GeneratorChannels = 2, DiscriminatorChannels = 2,
    };

    private static Tensor<double> Tensor(JsonElement values, params int[] shape) => new(shape, new Vector<double>(Values(values)));

    // The PyTorch fixture stores parameters only. Batch normalization's running mean and variance
    // are buffers in the serialized model, never part of this optimizer vector.
    private static double[] Weights(NeuralNetworkBase<double> network) =>
        network.CollectTrainableParameters().SelectMany(parameter => parameter.ToArray()).ToArray();

    [Fact]
    public void Seed_ReproducesBothNetworksAcrossUnrelatedConstructions()
    {
        static (double[] Generator, double[] Discriminator) Untrained(int seed)
        {
            var options = Small();
            options.Seed = seed;
            var model = new DCGAN<double>(options);
            model.Generator.MaterializeParameters();
            model.Discriminator.MaterializeParameters();
            return (Weights(model.Generator), Weights(model.Discriminator));
        }

        var first = Untrained(17);
        var other = Untrained(42);
        var repeat = Untrained(17);
        Assert.Equal(first.Generator, repeat.Generator);
        Assert.Equal(first.Discriminator, repeat.Discriminator);
        Assert.NotEqual(first.Generator, other.Generator);
        Assert.NotEqual(first.Discriminator, other.Discriminator);
    }

    private static void SetTrainableWeights(NeuralNetworkBase<double> network, JsonElement weights)
    {
        network.MaterializeParameters();
        var values = Values(weights);
        var parameters = network.CollectTrainableParameters();
        Assert.Equal(values.Length, parameters.Sum(p => p.Length));
        int offset = 0;
        foreach (var parameter in parameters)
        {
            parameter.CopyFromArray(values.AsSpan(offset, parameter.Length).ToArray());
            offset += parameter.Length;
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData("authors")]
    [InlineData("kernel4_wide")]
    [InlineData("mnist28_kernel3")]
    public async Task TrainingAndGeneration_MatchTheAuthorsModel(string configuration)
    {
        await Task.Yield();
        var reference = Load("dcgan_reference.json", configuration);
        var c = reference.GetProperty("options");
        int Whole(string name) => c.GetProperty(name).GetInt32();
        var options = new DCGANOptions
        {
            LatentSize = Whole("latent"), ImageChannels = Whole("channels"), ImageHeight = Whole("height"), ImageWidth = Whole("width"),
            GeneratorChannels = Whole("ngf"), DiscriminatorChannels = Whole("ndf"), KernelSize = Whole("kernel"),
            LeakySlope = c.GetProperty("slope").GetDouble(), Beta1 = c.GetProperty("beta1").GetDouble(), Beta2 = c.GetProperty("beta2").GetDouble(),
            WeightDecay = c.GetProperty("decay").GetDouble(), InitialLearningRate = c.GetProperty("rate").GetDouble(),
            EvaluationMode = false,
        };
        var model = new DCGAN<double>(options);
        SetTrainableWeights(model.Generator, reference.GetProperty("beforeG"));
        SetTrainableWeights(model.Discriminator, reference.GetProperty("beforeD"));

        int batch = Whole("batch");
        foreach (var step in reference.GetProperty("steps").EnumerateArray())
        {
            var (discriminatorLoss, generatorLoss) = model.TrainStep(
                Tensor(step.GetProperty("x"), batch, options.ImageChannels, options.ImageHeight, options.ImageWidth),
                Tensor(step.GetProperty("z"), batch, options.LatentSize));
            Assert.Equal(step.GetProperty("lossD").GetDouble(), discriminatorLoss, 7);
            Assert.Equal(step.GetProperty("lossG").GetDouble(), generatorLoss, 7);
            AssertClose(Values(step.GetProperty("afterD")), Weights(model.Discriminator), "discriminator weights", 1e-7);
            AssertClose(Values(step.GetProperty("afterG")), Weights(model.Generator), "generator weights", 1e-7);
        }

        AssertClose(Values(reference.GetProperty("images")), model.Predict(Tensor(reference.GetProperty("z"), 4, options.LatentSize)).ToArray(),
            "generated images", 1e-7);
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreTheAuthorsFaceModel()
    {
        await Task.Yield();
        var model = new DCGAN<float>();
        // ngf = ndf = 128, nz = 100, 5x5 kernels, no biases, 64x64 RGB.
        model.Generator.MaterializeParameters();
        model.Discriminator.MaterializeParameters();
        Assert.Equal(18_885_760L, model.Generator.TrainableParameterCount);
        Assert.Equal(17_232_768L, model.Discriminator.TrainableParameterCount);

        var weights = model.Discriminator.GetParameters().ToArray();
        double deviation = Math.Sqrt(weights.Take(9600).Average(w => (double)w * w));
        Assert.InRange(deviation, 0.019, 0.021);
    }

    [Fact(Timeout = 120000)]
    public async Task Noise_FollowsTheChosenDistribution()
    {
        await Task.Yield();
        var uniform = new DCGAN<double>(Small()).GenerateRandomNoiseTensor(400, 25).ToArray();
        Assert.All(uniform, v => Assert.InRange(v, -1.0, 1.0));
        Assert.InRange(uniform.Average(v => v * v), 0.31, 0.36);

        var options = Small();
        options.LatentDistribution = GanLatentDistribution.Normal;
        var normal = new DCGAN<double>(options).GenerateRandomNoiseTensor(400, 25).ToArray();
        Assert.InRange(normal.Average(v => v * v), 0.93, 1.07);
        Assert.Contains(normal, v => Math.Abs(v) > 1.5);
    }

    [Fact(Timeout = 300000)]
    public async Task SavedLoadedAndClonedModels_GenerateTheSame()
    {
        await Task.Yield();
        var model = new DCGAN<double>(Small());
        model.TrainStep(Random(1, 4, 3, 16, 16), Random(2, 4, 6));
        var noise = Random(3, 3, 6);
        var expected = model.Predict(noise).ToArray();
        Assert.Equal(expected, model.Predict(noise).ToArray());
        Assert.Equal(expected, model.Clone().Predict(noise).ToArray());

        var loaded = new DCGAN<double>(Small());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(noise).ToArray());
        // A row alone gives the same image as in the batch, since the gathered statistics are used.
        AssertClose(expected.Take(3 * 16 * 16).ToArray(), model.Predict(Random(3, 1, 6)).ToArray(), "first image alone", 1e-12);
    }

    private static double[] TrainedDiscriminator(Action<DCGAN<double>> change, DCGANOptions? options = null, ILossFunction<double>? loss = null,
        bool generator = false)
    {
        var model = new DCGAN<double>(options ?? Small(), lossFunction: loss);
        int seed = 5;
        foreach (var network in new[] { model.Generator, model.Discriminator })
        {
            network.MaterializeParameters();
            var random = new Random(seed++);
            network.SetParameters(new Vector<double>(Enumerable.Range(0, network.GetParameters().Length).Select(_ => random.NextDouble() - 0.4).ToArray()));
        }

        change(model);
        model.TrainStep(Random(8, 4, 3, 16, 16), Random(9, 4, 6));
        return (generator ? model.Generator : model.Discriminator).GetParameters().ToArray();
    }

    [Fact(Timeout = 300000)]
    public async Task TrainingAids_ChangeTheNetworkTheyAreFor()
    {
        await Task.Yield();
        var plain = TrainedDiscriminator(_ => { });
        var plainGenerator = TrainedDiscriminator(_ => { }, generator: true);
        Assert.Equal(plain, TrainedDiscriminator(_ => { }));

        Assert.NotEqual(plain, TrainedDiscriminator(m => m.EnableGradientPenalty(true, 5.0)));
        Assert.Equal(plain, TrainedDiscriminator(m => m.EnableFeatureMatching()));
        Assert.NotEqual(plainGenerator, TrainedDiscriminator(m => m.EnableFeatureMatching(), generator: true));
        Assert.NotEqual(plain, TrainedDiscriminator(_ => { }, loss: new MeanSquaredErrorLoss<double>()));
        // Switched off as a group.
        Assert.Equal(plain, TrainedDiscriminator(m => { m.EnableGradientPenalty(); m.UseAuxiliaryLoss = false; }));

        var twoSteps = Small();
        twoSteps.CriticIterations = 2;
        Assert.NotEqual(plain, TrainedDiscriminator(_ => { }, twoSteps));
        var clipped = Small();
        clipped.MaxGradNorm = 1e-9;
        Assert.NotEqual(plain, TrainedDiscriminator(_ => { }, clipped));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    public void MaxGradNorm_OfZeroOrLess_TurnsClippingOff(double norm)
    {
        double[] Train(double maxGradNorm)
        {
            var options = Small();
            options.Seed = 3;
            options.MaxGradNorm = maxGradNorm;
            var model = new DCGAN<double>(options);
            for (int step = 0; step < 2; step++)
                model.Train(Random(1 + step, 2, options.LatentSize), Random(5 + step, 2, options.ImageChannels, options.ImageHeight, options.ImageWidth));
            return Weights(model.Generator).Concat(Weights(model.Discriminator)).ToArray();
        }

        // No gradient reaches a norm of 1e9, so that bound never clips either.
        AssertClose(Train(1e9), Train(norm), "weights after two steps", 1e-9);
        Assert.NotEqual(Train(1e-9), Train(norm));
    }

    [Fact]
    public void MaxGradNorm_MustBeFinite_InEveryGan()
    {
        foreach (double norm in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            foreach (Action validate in new Action[]
            {
                new GenerativeAdversarialNetworkOptions { MaxGradNorm = norm }.Validate, new ConditionalGANOptions { MaxGradNorm = norm }.Validate,
                new DCGANOptions { MaxGradNorm = norm }.Validate, new BigGANOptions { MaxGradNorm = norm }.Validate,
                new ProgressiveGANOptions { MaxGradNorm = norm }.Validate, new Pix2PixOptions { MaxGradNorm = norm }.Validate,
                new CycleGANOptions { MaxGradNorm = norm }.Validate, new SAGANOptions { MaxGradNorm = norm }.Validate,
                new InfoGANOptions { MaxGradNorm = norm }.Validate, new StyleGANOptions { MaxGradNorm = norm }.Validate,
                new WGANOptions { MaxGradNorm = norm }.Validate, new WGANGPOptions { MaxGradNorm = norm }.Validate,
            })
            {
                Assert.Contains("MaxGradNorm", Assert.ThrowsAny<ArgumentException>(validate).Message);
            }
        }

        foreach (double norm in new[] { 0.0, -1.0 })
        {
            new GenerativeAdversarialNetworkOptions { MaxGradNorm = norm }.Validate();
            new BigGANOptions { MaxGradNorm = norm }.Validate();
            new ProgressiveGANOptions { MaxGradNorm = norm }.Validate();
            new Pix2PixOptions { MaxGradNorm = norm }.Validate();
            new CycleGANOptions { MaxGradNorm = norm }.Validate();
        }
    }

    [Fact]
    public void LatentDistribution_ChangedToAnUndefinedValue_IsRefusedWhenDrawing()
    {
        var options = Small();
        var model = new DCGAN<double>(options);
        options.LatentDistribution = (GanLatentDistribution)2;
        Assert.Throws<InvalidOperationException>(() => model.GenerateRandomNoiseTensor(2, options.LatentSize));
    }

    [Fact]
    public void SettingsOutOfRange_AreRefused()
    {
        foreach (Action<DCGANOptions> change in new Action<DCGANOptions>[]
        {
            o => o.ImageHeight = 4, o => o.ImageWidth = 18, o => o.KernelSize = 2, o => o.CriticIterations = 0, o => o.Beta1 = 1,
            o => o.WeightDecay = -1, o => o.LatentSize = 0, o => o.LeakySlope = -1, o => o.InitializationDeviation = 0, o => o.MaxGradNorm = double.NaN,
            o => o.LatentDistribution = (GanLatentDistribution)2,
            o => o.WeightDecay = double.PositiveInfinity, o => o.LeakySlope = double.PositiveInfinity,
        })
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => new DCGAN<double>(options));
        }
    }
}
