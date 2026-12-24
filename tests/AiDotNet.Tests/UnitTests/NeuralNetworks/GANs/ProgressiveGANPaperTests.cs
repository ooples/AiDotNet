using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.GANs.ImageTranslationReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// The progressive GAN against a double-precision PyTorch implementation of the paper (Karras et al. 2018), through every
/// phase of its growth, and what the options promise.
/// </summary>
[Collection("NonParallelIntegration")]
public class ProgressiveGANPaperTests
{
    private static ProgressiveGANOptions Small() => new()
    {
        LatentSize = 6, ImageChannels = 1, MaxResolutionLevel = 2, GeneratorChannels = 4, DiscriminatorChannels = 4, ChannelBudget = 16,
        FadeImages = 8, StabilizationImages = 4,
    };

    // The reference visits the layers of each resolution together, in optimizer registration
    // order. The serialized vector instead groups all resolutions of each declared layer array.
    private static IReadOnlyList<Tensor<double>> Weights(NeuralNetworkBase<double> network)
    {
        network.MaterializeParameters();
        return network.CollectModelTrainableTensors();
    }

    private static double[] Flat(NeuralNetworkBase<double> network) =>
        Weights(network).SelectMany(parameter => parameter.ToArray()).ToArray();

    private static void Fill(NeuralNetworkBase<double> network, double[] values)
    {
        var parameters = Weights(network);
        Assert.Equal(values.Length, parameters.Sum(parameter => parameter.Length));
        int offset = 0;
        foreach (var parameter in parameters)
        {
            parameter.CopyFromArray(values.AsSpan(offset, parameter.Length).ToArray());
            offset += parameter.Length;
        }
    }

    private static void Randomize(ProgressiveGAN<double> model)
    {
        Fill(model.Generator, Random(21, Flat(model.Generator).Length).ToArray());
        Fill(model.Discriminator, Random(22, Flat(model.Discriminator).Length).ToArray());
    }

    private static ProgressiveGAN<double> Referenced(JsonElement reference, double penalty)
    {
        var c = reference.GetProperty("options");
        int Whole(string name) => c.GetProperty(name).GetInt32();
        double Real(string name) => c.GetProperty(name).GetDouble();
        var model = new ProgressiveGAN<double>(new ProgressiveGANOptions
        {
            LatentSize = Whole("latent"), ImageChannels = Whole("channels"), MaxResolutionLevel = Whole("max_level"),
            GeneratorChannels = Whole("g"), DiscriminatorChannels = Whole("d"), ChannelBudget = Whole("budget"), LeakySlope = Real("slope"),
            MinibatchStdDevGroupSize = Whole("group"), InitialLearningRate = Real("rate"), Beta1 = Real("beta1"), Beta2 = Real("beta2"),
            DriftPenalty = Real("drift"), AverageDecay = Real("average"), GradientPenaltyWeight = penalty, AutomaticGrowth = false,
            StartResolutionLevel = reference.GetProperty("steps")[0].GetProperty("level").GetInt32(),
        });
        Fill(model.Generator, Values(reference.GetProperty("beforeG")));
        Fill(model.Discriminator, Values(reference.GetProperty("beforeD")));
        if (model.AveragedGenerator is { } average) Fill(average, Values(reference.GetProperty("beforeG")));
        return model;
    }

    [Theory(Timeout = 600000)]
    [InlineData("growing")]
    [InlineData("groups_fading")]
    public async Task TrainingThroughEveryPhase_MatchesThePaper(string configuration)
    {
        await Task.Yield();
        var reference = Load("progressive_gan_reference.json", configuration);
        var model = Referenced(reference, penalty: 0.0);
        int batch = reference.GetProperty("options").GetProperty("batch").GetInt32(), size = 4 << model.MaxResolutionLevel;
        int channels = reference.GetProperty("options").GetProperty("channels").GetInt32(), number = 0;
        foreach (var step in reference.GetProperty("steps").EnumerateArray())
        {
            while (model.CurrentResolutionLevel < step.GetProperty("level").GetInt32()) model.Grow();
            model.Alpha = step.GetProperty("alpha").GetDouble();
            model.Train(new Tensor<double>([batch, model.LatentSize], new Vector<double>(Values(step.GetProperty("z")))),
                new Tensor<double>([batch, channels, size, size], new Vector<double>(Values(step.GetProperty("x")))));
            number++;
            Assert.Equal(step.GetProperty("lossG").GetDouble(), model.GetLastLoss(), 8);
            AssertClose(Values(step.GetProperty("afterD")), Flat(model.Discriminator), $"discriminator weights after step {number}", 1e-7);
            AssertClose(Values(step.GetProperty("afterG")), Flat(model.Generator), $"generator weights after step {number}", 1e-7);
        }

        var images = model.Predict(new Tensor<double>([3, model.LatentSize], new Vector<double>(Values(reference.GetProperty("z")))));
        Assert.Equal(new[] { 3, channels, size, size }, images.Shape.ToArray());
        AssertClose(Values(reference.GetProperty("images")), images.ToArray(), "generated images", 1e-7);
    }

    // Between an image and itself every random point is the image, so the penalty has one value.
    [Theory(Timeout = 300000)]
    [InlineData("growing")]
    [InlineData("groups_fading")]
    public async Task GradientPenalty_MatchesThePaper(string configuration)
    {
        await Task.Yield();
        var reference = Load("progressive_gan_reference.json", configuration);
        var model = Referenced(reference, penalty: 0.0);
        var last = reference.GetProperty("steps").EnumerateArray().Last();
        Fill(model.Discriminator, Values(last.GetProperty("afterD")));
        int level = last.GetProperty("level").GetInt32(), side = 4 << level;
        var body = (ProgressiveDiscriminatorBody<double>)model.Discriminator.Layers[0];
        var images = new Tensor<double>([4, reference.GetProperty("options").GetProperty("channels").GetInt32(), side, side],
            new Vector<double>(Values(reference.GetProperty("penaltyImages"))));
        var alpha = new Tensor<double>([1], new Vector<double>([last.GetProperty("alpha").GetDouble()]));
        var parameters = Weights(model.Discriminator);
        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var penalty = WassersteinCriticStep<double>.GradientPenalty(AiDotNetEngine.Current, images, images,
            points => body.Score(points, alpha, level, alpha[0] < 1.0, null), new Random(1));
        Assert.Equal(reference.GetProperty("penalty").GetDouble(), penalty.ToArray().Single(), 6);
        var gradients = tape.ComputeGradients(penalty, parameters);
        var flat = parameters.SelectMany(parameter => gradients.TryGetValue(parameter, out var gradient)
            ? gradient.ToArray() : new double[parameter.Length]).ToArray();
        AssertClose(Values(reference.GetProperty("penaltyGradient")), flat, "gradient penalty parameter derivatives", 1e-6);
    }

    [Fact(Timeout = 120000)]
    public async Task ManualGrowth_SynchronizesTheCriticAndKeepsPriorPenaltyMeasurable()
    {
        await Task.Yield();
        var options = Small();
        options.AutomaticGrowth = false;
        options.StartResolutionLevel = 1;
        using var model = new ProgressiveGAN<double>(options);
        model.Alpha = 0.5;
        var body = (ProgressiveDiscriminatorBody<double>)model.Discriminator.Layers[0];
        Assert.Equal(1, body.Level);
        Assert.Equal(0.5, body.Alpha);
        var real = Random(10, 4, 1, 16, 16);
        model.DiscriminateImages(real);
        model.EnableGradientPenalty(true, 1.0);
        model.Train(Random(11, 4, 6), real);
        model.Grow();
        Assert.Equal(2, body.Level);
        Assert.Equal(0.0, body.Alpha);
        Assert.True(model.ComputeAuxiliaryLoss() >= 0.0);
    }

    [Fact]
    public void ManualGrowth_UpdatesAllInferencePathsBeforeTraining()
    {
        var options = Small();
        options.AutomaticGrowth = false;
        options.StartResolutionLevel = 1;
        var model = new ProgressiveGAN<double>(options);
        var body = (ProgressiveDiscriminatorBody<double>)model.Discriminator.Layers[0];
        var images = Random(12, 4, 1, 16, 16);

        void CheckPhase(int level, double alpha)
        {
            foreach (var generator in new[] { model.Generator, model.AveragedGenerator! })
            {
                var active = (ProgressiveGeneratorBody<double>)generator.Layers[0];
                Assert.Equal(level, active.Level);
                Assert.Equal(alpha, active.Alpha);
            }

            var fade = new Tensor<double>([1], new Vector<double>([alpha]));
            var expected = body.Score(body.Shrink(images, model.MaxResolutionLevel - level), fade, level, alpha < 1, null);
            AssertClose(expected.ToArray(), model.DiscriminateImages(images).ToArray(), "current critic scores");
        }

        CheckPhase(1, 1.0);
        model.Alpha = 0.5;
        CheckPhase(1, 0.5);
        model.Grow();
        CheckPhase(2, 0.0);
    }

    [Fact(Timeout = 120000)]
    public async Task AuxiliaryLoss_UsesTheRememberedResolutionAfterGrowth()
    {
        await Task.Yield();
        var options = Small();
        options.AutomaticGrowth = false;
        var model = new ProgressiveGAN<double>(options);
        model.EnableFeatureMatching();
        var images = Random(10, 4, 1, 16, 16);
        model.Train(Random(11, 4, 6), images);
        double features = model.ComputeFeatureMatchingLoss();
        Assert.InRange(model.ComputeAuxiliaryLoss(), 0.0, double.MaxValue);
        model.Grow();
        model.Alpha = 0.5;
        Assert.Equal(features, model.ComputeFeatureMatchingLoss(), 10);
        Assert.InRange(model.ComputeAuxiliaryLoss(), 0.0, double.MaxValue);
        Assert.InRange(model.ComputeGradientPenalty(images, images), 0.0, double.MaxValue);
    }

    [Fact]
    public void PredictWithGradients_TracksTheLatentInput()
    {
        var model = new ProgressiveGAN<double>(Small());
        var input = Random(1, 2, model.LatentSize);
        using var tape = new GradientTape<double>();
        var images = model.PredictWithGradients(input);
        var total = AiDotNetEngine.Current.ReduceSum(images, [0, 1, 2, 3], keepDims: false);
        var gradient = tape.ComputeGradients(total, new[] { input })[input].ToArray();
        Assert.Contains(gradient, value => value != 0 && !double.IsInfinity(value) && !double.IsNaN(value));
    }

    [Fact(Timeout = 120000)]
    public async Task Networks_GrowOnThePapersSchedule()
    {
        await Task.Yield();
        var model = new ProgressiveGAN<double>(Small());
        var phases = new List<(int Level, double Alpha)>();
        for (int step = 0; step < 9; step++)
        {
            model.Train(Random(step, 4, 6), Random(50 + step, 4, 1, 16, 16));
            phases.Add((model.CurrentResolutionLevel, model.Alpha));
        }

        // 4 images settle the first size; each further one fades in over 8 and settles over 4.
        Assert.Equal(new[] { (0, 1.0), (1, 0.0), (1, 0.5), (1, 1.0), (2, 0.0), (2, 0.5), (2, 1.0), (2, 1.0), (2, 1.0) }, phases);
        Assert.Equal(36, model.ImagesShown);
        Assert.Equal(16, model.GetCurrentResolution());
        Assert.Throws<InvalidOperationException>(model.Grow);
        Assert.Throws<InvalidOperationException>(() => model.Alpha = 0.5);
    }

    // Counted from table 2 of the paper: 23.1 million weights in each network.
    [Fact]
    public void Defaults_AreThePapersModel()
    {
        long Count(int inputs, int outputs, int kernel) => (long)inputs * outputs * Math.Max(1, kernel * kernel) + outputs;
        int[] widths = [512, 512, 512, 512, 256, 128, 64, 32, 16];
        Assert.Equal(widths, Enumerable.Range(0, 9).Select(level => ProgressiveGanArchitecture.Width(level, 512, 8192)));
        long generator = Count(512, 8192, 0) + widths.Sum(w => Count(w, w, 3) + Count(w, 3, 1));
        long discriminator = Count(513, 512, 3) + Count(512, 512, 4) + Count(512, 1, 0) + widths.Sum(w => Count(3, w, 1));
        for (int level = 1; level < 9; level++)
        {
            generator += Count(widths[level - 1], widths[level], 3);
            discriminator += Count(widths[level], widths[level], 3) + Count(widths[level], widths[level - 1], 3);
        }

        var model = new ProgressiveGAN<float>(new ProgressiveGANOptions { AverageDecay = 0.0 });
        Assert.Equal(generator, model.Generator.GetParameterCount());
        Assert.Equal(discriminator, model.Discriminator.GetParameterCount());
        Assert.InRange(generator, 23_000_000, 23_200_000);
        Assert.InRange(discriminator, 23_000_000, 23_200_000);
    }

    [Fact(Timeout = 300000)]
    public async Task SavedLoadedAndClonedModels_ContinueAlike()
    {
        await Task.Yield();
        var model = new ProgressiveGAN<double>(Small());
        for (int step = 0; step < 3; step++) model.Train(Random(step, 4, 6), Random(50 + step, 4, 1, 16, 16));
        var noise = Random(3, 3, 6);
        var expected = model.Predict(noise).ToArray();
        Assert.Equal(expected, model.Predict(noise).ToArray());
        var loaded = new ProgressiveGAN<double>(Small());
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, (ProgressiveGAN<double>)model.Clone() })
        {
            Assert.Equal(expected, copy.Predict(noise).ToArray());
            Assert.Equal(model.ImagesShown, copy.ImagesShown);
            Assert.Equal(model.CurrentResolutionLevel, copy.CurrentResolutionLevel);
            Assert.Equal(model.Alpha, copy.Alpha);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task EveryTrainingSetting_ChangesTraining()
    {
        await Task.Yield();
        double[] Train(Action<ProgressiveGANOptions> change, bool generator = true, Action<ProgressiveGAN<double>>? aid = null, int steps = 1)
        {
            var options = Small();
            options.Seed = 5;
            options.AutomaticGrowth = false;
            options.StartResolutionLevel = 1;
            change(options);
            var model = new ProgressiveGAN<double>(options);
            Randomize(model);
            aid?.Invoke(model);
            for (int step = 0; step < steps; step++)
            {
                if (step == 1) model.Grow();
                model.Train(Random(step, 4, 6), Random(50 + step, 4, 1, 16, 16));
            }

            return Flat(generator ? model.Generator : model.Discriminator);
        }

        var generator = Train(_ => { });
        var discriminator = Train(_ => { }, generator: false);
        Assert.Equal(generator, Train(_ => { }));
        Assert.NotEqual(generator, Train(o => o.UsePixelNormalization = false));
        Assert.NotEqual(generator, Train(o => o.NormalizeLatent = false));
        Assert.NotEqual(generator, Train(o => o.UseEqualizedLearningRate = false));
        Assert.NotEqual(generator, Train(o => o.CriticIterations = 2));
        Assert.NotEqual(generator, Train(o => o.MaxGradNorm = 1e-9));
        Assert.NotEqual(generator, Train(_ => { }, aid: m => m.Alpha = 0.5));
        Assert.NotEqual(generator, Train(_ => { }, aid: m => m.EnableFeatureMatching()));
        Assert.NotEqual(discriminator, Train(o => o.GradientPenaltyWeight = 0.0, generator: false));
        Assert.NotEqual(discriminator, Train(o => o.DriftPenalty = 5.0, generator: false));
        Assert.NotEqual(discriminator, Train(o => o.MinibatchStdDevGroupSize = 2, generator: false));
        Assert.NotEqual(discriminator.Length, Train(o => o.UseMinibatchStdDev = false, generator: false).Length);
        Assert.NotEqual(Train(_ => { }, steps: 2), Train(o => o.ResetOptimizersOnGrowth = false, steps: 2));
    }

    [Fact]
    public void Seed_FixesTheUntrainedWeights()
    {
        double[] Weights(int seed)
        {
            var options = Small();
            options.Seed = seed;
            var model = new ProgressiveGAN<double>(options);
            return Flat(model.Generator).Concat(Flat(model.Discriminator)).ToArray();
        }

        Assert.Equal(Weights(4), Weights(4));
        Assert.NotEqual(Weights(4), Weights(5));
    }

    [Fact]
    public void LevelZero_HasNoLowerResolutionToFadeFrom()
    {
        double[] TrainCritic(double alpha)
        {
            var options = Small();
            options.AutomaticGrowth = false;
            options.StartResolutionLevel = 0;
            options.GradientPenaltyWeight = 0;
            using var model = new ProgressiveGAN<double>(options) { Alpha = alpha };
            Randomize(model);
            model.Train(Random(1, 4, 6), Random(2, 4, 1, 16, 16));
            return Flat(model.Discriminator);
        }

        Assert.Equal(TrainCritic(1), TrainCritic(0));
    }

    [Fact]
    public void WrongShapesAndSettings_AreRefused()
    {
        var model = new ProgressiveGAN<double>(Small());
        Assert.Throws<ArgumentException>("input", () => model.Train(Random(1, 2, 6, 1), Random(2, 2, 1, 16, 16)));
        Assert.Throws<ArgumentException>("expectedOutput", () => model.Train(Random(1, 2, 6), Random(2, 2, 1)));
        Assert.Throws<ArgumentException>("expectedOutput", () => model.Train(Random(1, 2, 6), Random(2, 2, 1, 16, 16, 1)));
        Assert.Equal(0, model.ImagesShown);
        Assert.Throws<ArgumentException>(() => model.Train(Random(1, 2, 5), Random(2, 2, 1, 16, 16)));
        Assert.Throws<ArgumentException>(() => model.Train(Random(1, 2, 6), Random(2, 2, 1, 8, 8)));
        foreach (Action<ProgressiveGANOptions> change in new Action<ProgressiveGANOptions>[]
        {
            o => o.MaxResolutionLevel = 11, o => o.StartResolutionLevel = 3, o => o.FadeImages = -1, o => o.StabilizationImages = -1,
            o => o.ChannelBudget = 0, o => o.LeakySlope = -1, o => o.MinibatchStdDevGroupSize = -1, o => o.GradientPenaltyWeight = -1,
            o => o.LeakySlope = double.PositiveInfinity, o => o.DriftPenalty = double.PositiveInfinity,
            o => o.GradientPenaltyWeight = double.PositiveInfinity, o => o.MaxGradNorm = double.PositiveInfinity,
            o => o.DriftPenalty = -1, o => o.Beta1 = 1, o => o.Beta2 = 1, o => o.AverageDecay = 1, o => o.CriticIterations = 0,
        })
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => new ProgressiveGAN<double>(options));
        }
    }
}
