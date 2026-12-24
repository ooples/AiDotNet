using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines.Autodiff;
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

    private static GenerativeAdversarialNetwork<double> Create(string model, int discriminatorSteps = 1,
        double maxGradNorm = 0, ILossFunction<double>? loss = null)
    {
        if (model == "SAGAN")
            return new SAGAN<double>(8, 1, 16, 16, new SAGANOptions
            {
                GeneratorChannels = 4, DiscriminatorChannels = 4, UseSpectralNormalization = false, CriticIterations = discriminatorSteps, Seed = 3,
                MaxGradNorm = maxGradNorm,
            }, attentionLayers: [1], lossFunction: loss);
        return new ConditionalGAN<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Simple,
                inputSize: 11, outputSize: 16),
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, NetworkComplexity.Simple,
                inputSize: 16, outputSize: 1),
            3, InputType.OneDimensional, lossFunction: loss,
            options: new ConditionalGANOptions { DiscriminatorSteps = discriminatorSteps, Seed = 3, MaxGradNorm = maxGradNorm });
    }

    private static Tensor<double> Real(string model) => model == "SAGAN" ? Random(1, Batch, 1, 16, 16) : Random(1, Batch, 16);

    private static void Fill(NeuralNetworkBase<double> network, int? seed)
    {
        network.MaterializeParameters();
        int count = network.GetParameters().Length;
        // Keep the dense conditional discriminator away from the BCE saturation floor so the
        // unclipped generator actually has a gradient to compare against.
        network.UpdateParameters(seed is { } value
            ? new Vector<double>(Random(value, count).ToArray().Select(v => 0.1 * v).ToArray())
            : new Vector<double>(count));
    }

    private static (double Discriminator, double Generator) Step(GenerativeAdversarialNetwork<double> gan, string model)
    {
        var noise = Random(2, Batch, 8);
        return gan is ConditionalGAN<double> conditional
            ? conditional.TrainStep(Real(model), conditional.CreateOneHotCondition(Batch, 1), noise)
            : gan.TrainStep(Real(model), noise);
    }

    private static int Steps(NeuralNetworkBase<double> network) =>
        network.CustomEagerStepCount + network.CustomFusedStepCount + network.CustomOutsidePlanStepCount;

    private static void Initialize(GenerativeAdversarialNetwork<double> gan)
    {
        Fill(gan.Generator, 11);
        Fill(gan.Discriminator, 12);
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
        double loss = Step(gan, model).Discriminator;
        Assert.Equal(2.0 * Math.Log(2.0), loss, 9);
    }

    [Theory(Timeout = 300000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task DiscriminatorSteps_ControlsTheExactNumberOfUpdates(string model)
    {
        await Task.Yield();
        using var gan = Create(model, discriminatorSteps: 2);
        Initialize(gan);
        Step(gan, model);
        Assert.Equal(2, Steps(gan.Discriminator));
        Assert.Equal(1, Steps(gan.Generator));
    }

    [Theory(Timeout = 300000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task EnablingGradientPenaltyAfterTraining_RaisesTheNextDiscriminatorLoss(string model)
    {
        await Task.Yield();
        using var plain = Create(model);
        using var changed = Create(model);
        Initialize(plain);
        Initialize(changed);
        Assert.Equal(Step(plain, model), Step(changed, model));
        Assert.Equal(plain.Discriminator.GetParameters().ToArray(), changed.Discriminator.GetParameters().ToArray());
        changed.EnableGradientPenalty(true, 10.0);
        var baseline = Step(plain, model);
        var penalized = Step(changed, model);
        Assert.True(penalized.Discriminator > baseline.Discriminator);
        Assert.NotEqual(plain.Discriminator.GetParameters().ToArray(), changed.Discriminator.GetParameters().ToArray());
    }

    [Theory(Timeout = 300000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task MaxGradNorm_ReducesBothUpdatesBelowAdamsEpsilonScale(string model)
    {
        await Task.Yield();
        static double[] Weights(NeuralNetworkBase<double> network) =>
            network.CollectTrainableParameters().SelectMany(p => p.ToArray()).ToArray();
        static double Change(double[] initial, NeuralNetworkBase<double> trained)
            => initial.Zip(Weights(trained), (a, b) => Math.Abs(a - b)).Max();

        using var plain = Create(model);
        using var clipped = Create(model, maxGradNorm: 1e-16);
        Initialize(plain);
        Initialize(clipped);
        var generator = Weights(plain.Generator);
        var discriminator = Weights(plain.Discriminator);
        Assert.Equal(generator, Weights(clipped.Generator));
        Assert.Equal(discriminator, Weights(clipped.Discriminator));
        Step(plain, model);
        Step(clipped, model);
        Assert.True(Change(generator, clipped.Generator) < Change(generator, plain.Generator) * 0.01);
        Assert.True(Change(discriminator, clipped.Discriminator) < Change(discriminator, plain.Discriminator) * 0.01);
    }

    [Theory(Timeout = 300000)]
    [InlineData("SAGAN")]
    [InlineData("ConditionalGAN")]
    public async Task FeatureMatching_AddsToTheGeneratorLossOnly(string model)
    {
        await Task.Yield();
        using var plain = Create(model);
        using var matched = Create(model);
        Initialize(plain);
        Initialize(matched);
        matched.EnableFeatureMatching();
        var baseline = Step(plain, model);
        var result = Step(matched, model);
        Assert.True(result.Generator > baseline.Generator);
        Assert.Equal(baseline.Discriminator, result.Discriminator);
        Assert.NotEqual(plain.Generator.GetParameters().ToArray(), matched.Generator.GetParameters().ToArray());
        Assert.Equal(plain.Discriminator.GetParameters().ToArray(), matched.Discriminator.GetParameters().ToArray());
        Assert.All(matched.Generator.GetParameters().ToArray().Concat(matched.Discriminator.GetParameters().ToArray()),
            value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Theory]
    [InlineData("hinge", 1.0)]
    [InlineData("squared", 2.5)]
    [InlineData("wasserstein", 1.0)]
    public void GeneratedScoresReceiveTheNegativeClassGradient(string kind, double expected)
    {
        ILossFunction<double> loss = kind switch
        {
            "hinge" => new HingeLoss<double>(),
            "squared" => new SquaredHingeLoss<double>(),
            _ => new WassersteinLoss<double>(),
        };
        using var gan = Create("ConditionalGAN", loss: loss);
        var scores = new Tensor<double>(new[] { 0.25 }, new[] { 1, 1 });
        using var tape = new GradientTape<double>();
        var generated = gan.AdversarialLoss(scores, targetIsReal: false);
        var gradients = tape.ComputeGradients(generated, new[] { scores });
        Assert.Equal(expected, gradients[scores][0], 12);
    }

    [Fact(Timeout = 120000)]
    public async Task ConditionalGeneration_AcceptsLatentsAndAlreadyConditionedRows()
    {
        await Task.Yield();
        using var gan = Assert.IsType<ConditionalGAN<double>>(Create("ConditionalGAN"));
        Initialize(gan);
        var noise = Random(2, Batch, 8);
        var classes = gan.CreateOneHotCondition(Batch, 1);
        var packed = new Tensor<double>(new[] { Batch, 11 });
        for (int b = 0; b < Batch; b++)
        {
            for (int i = 0; i < 8; i++) packed[b, i] = noise[b, i];
            packed[b, 9] = 1.0;
        }
        Assert.Equal(gan.Predict(noise).ToArray(), gan.GenerateImages(noise).ToArray());
        Assert.Equal(gan.GenerateConditional(noise, classes).ToArray(), gan.GenerateImages(packed).ToArray());
        Assert.Equal(gan.GenerateConditional(noise, classes).ToArray(), gan.Predict(packed).ToArray());
        Assert.Throws<ArgumentException>(() => gan.Predict(Random(2, Batch, 10)));
    }

    [Fact(Timeout = 120000)]
    public async Task FlatGenerator_TrainsThroughAnImageDiscriminator()
    {
        await Task.Yield();
        var generator = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Generative,
            inputSize: 8, outputSize: 16, layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(16, (IActivationFunction<double>)new TanhActivation<double>()),
            });
        var discriminator = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            inputDepth: 1, inputHeight: 4, inputWidth: 4, outputSize: 1, layers: new List<ILayer<double>>
            {
                new ConvolutionalLayer<double>(outputDepth: 2, kernelSize: 3, stride: 1, padding: 1),
                new FlattenLayer<double>(),
                new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()),
            });
        using var gan = new GenerativeAdversarialNetwork<double>(generator, discriminator, InputType.ThreeDimensional,
            lossFunction: new BinaryCrossEntropyWithLogitsLoss<double>());
        Initialize(gan);
        var before = gan.Generator.GetParameters().ToArray();
        gan.Train(Random(2, Batch, 8), Random(1, Batch, 1, 4, 4));
        Assert.Equal(1, Steps(gan.Generator));
        Assert.NotEqual(before, gan.Generator.GetParameters().ToArray());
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
            double[] Weights() => gan.Discriminator.CollectTrainableParameters().SelectMany(p => p.ToArray()).ToArray();
            var before = Weights();
            gan.TrainStep(Real(model), Random(2, Batch, 8));
            var after = Weights();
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
