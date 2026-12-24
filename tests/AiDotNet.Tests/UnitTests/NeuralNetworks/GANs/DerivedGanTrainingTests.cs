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
/// The training step that the GAN base class gives the models derived from it: the published loss, its number of discriminator
/// steps, and the gradient penalty and feature matching a caller switches on.
/// </summary>
[Collection("NonParallelIntegration")]
public class DerivedGanTrainingTests
{
    private const int Batch = 4;

    private static GenerativeAdversarialNetwork<double> Create(string model, int discriminatorSteps = 1, double maxGradNorm = 0.0)
    {
        if (model == "SAGAN")
            return new SAGAN<double>(8, 1, 16, 16, new SAGANOptions
            {
                MaxGradNorm = maxGradNorm,
                GeneratorChannels = 4, DiscriminatorChannels = 4, UseSpectralNormalization = false, CriticIterations = discriminatorSteps, Seed = 3,
            }, attentionLayers: [1]);
        return new ConditionalGAN<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Simple,
                inputSize: 11, outputSize: 16),
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, NetworkComplexity.Simple,
                inputSize: 16, outputSize: 1),
            3, InputType.OneDimensional, options: new ConditionalGANOptions { DiscriminatorSteps = discriminatorSteps, Seed = 3, MaxGradNorm = maxGradNorm });
    }

    private static Tensor<double> Real(string model) => model == "SAGAN" ? Random(1, Batch, 1, 16, 16) : Random(1, Batch, 16);

    private static void Fill(NeuralNetworkBase<double> network, int? seed)
    {
        network.MaterializeParameters();
        int count = network.GetParameters().Length;
        network.UpdateParameters(seed is { } value ? new Vector<double>(Random(value, count).ToArray()) : new Vector<double>(count));
    }

    private static (double[] Generator, double[] Discriminator) Train(string model, int steps = 1, Action<GenerativeAdversarialNetwork<double>>? change = null)
    {
        using var gan = Create(model, steps);
        Fill(gan.Generator, 11);
        Fill(gan.Discriminator, 12);
        change?.Invoke(gan);
        gan.Train(Random(2, Batch, 8), Real(model));
        var critic = gan.Discriminator;
        Assert.Equal(steps, critic.CustomEagerStepCount + critic.CustomFusedStepCount + critic.CustomOutsidePlanStepCount);
        return (gan.Generator.GetParameters().ToArray(), gan.Discriminator.GetParameters().ToArray());
    }

    // A discriminator of zeros gives every image the probability one half: log 2 for the real and log 2 for the generated images.
    [Theory(Timeout = 120000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task DiscriminatorLoss_IsTheSumOverRealAndGeneratedImages(string model)
    {
        await Task.Yield();
        using var gan = Create(model);
        Fill(gan.Discriminator, null);
        var noise = Random(2, Batch, 8);
        var classes = new Tensor<double>([Batch, 3]);
        for (int i = 0; i < Batch; i++) classes[i, 1] = 1.0;
        double loss = gan is ConditionalGAN<double> conditional
            ? conditional.TrainStep(Real(model), classes, noise).discriminatorLoss
            : gan.TrainStep(Real(model), noise).discriminatorLoss;
        Assert.Equal(2.0 * Math.Log(2.0), loss, 9);
    }

    [Theory(Timeout = 300000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task InheritedSettings_ChangeTheStep(string model)
    {
        await Task.Yield();
        var plain = Train(model);
        Assert.Equal(plain.Generator, Train(model).Generator);
        Assert.NotEqual(plain.Discriminator, Train(model, steps: 2).Discriminator);
        Assert.NotEqual(plain.Discriminator, Train(model, change: gan => gan.EnableGradientPenalty(true, 10.0)).Discriminator);
        var matched = Train(model, change: gan => gan.EnableFeatureMatching());
        Assert.NotEqual(plain.Generator, matched.Generator);
        Assert.Equal(plain.Discriminator, matched.Discriminator);
        Assert.All(matched.Generator.Concat(matched.Discriminator), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Theory(Timeout = 300000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task PenaltyAndClipping_AffectTheRequestedUpdates(string model)
    {
        await Task.Yield();
        (double Loss, double Movement) Measure(bool penalty, double norm)
        {
            using var gan = Create(model, maxGradNorm: norm);
            Fill(gan.Generator, 11);
            Fill(gan.Discriminator, 12);
            var before = gan.Discriminator.GetParameters().ToArray();
            gan.TrainStep(Real(model), Random(2, Batch, 8));
            var after = gan.Discriminator.GetParameters().ToArray();
            if (penalty) gan.EnableGradientPenalty(true, 10.0);
            var loss = gan.TrainStep(Real(model), Random(3, Batch, 8)).discriminatorLoss;
            return (loss, before.Zip(after, (a, b) => Math.Abs(a - b)).Sum());
        }

        var plain = Measure(false, 0.0);
        Assert.True(Measure(true, 0.0).Loss > plain.Loss);
        Assert.True(plain.Movement > 0);
        Assert.True(Measure(false, 1e-16).Movement < plain.Movement * 0.1);
    }

    [Fact]
    public void ConditionalGan_GenerateImagesAcceptsFullGeneratorRows()
    {
        using var gan = Create("ConditionalGAN");
        var input = Random(1, Batch, 11);
        Assert.Equal(gan.Generator.Predict(input).ToArray(), gan.GenerateImages(input).ToArray());
    }
}
