using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Foundational;
using AiDotNet.VisionLanguage.Generative;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The rate and weight decay a vision-language model trains with when it is given no optimizer: the value set in its
/// options, else its paper's, else the default its options document.
/// </summary>
public class ModelOptionsLearningRateTests
{
    private class Probe : NeuralNetwork<double>
    {
        public Probe(ModelOptions options)
            : base(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2,
                layers: new List<ILayer<double>>
                {
                    new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
                }))
        {
            Options = options;
        }
    }

    [PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 3e-6, WeightDecay = 0.07, Source = "Test recipe: an unnamed optimizer.")]
    private sealed class PaperRateProbe(ModelOptions options) : Probe(options);

    [PaperOptimizer(OptimizerKind.Unspecified, Component = "projector", LearningRate = 1e-3, Source = "Test recipe: one part.")]
    [PaperOptimizer(OptimizerKind.Unspecified, Phase = TrainingPhase.FineTuning, LearningRate = 4e-6, Source = "Test recipe: the model.")]
    private sealed class FineTuningRateProbe(ModelOptions options) : Probe(options);

    [PaperOptimizer(OptimizerKind.AdamW, Beta2 = 0.95, Source = "Test recipe: AdamW without a rate.")]
    private sealed class NoRateRecipeProbe(ModelOptions options) : Probe(options);

    private static AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> Settings(
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer)
        => Assert.IsType<AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(optimizer).GetOptions());

    private static AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> OwnOptimizer(Probe model)
        => Settings(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model));

    public static IEnumerable<object[]> Families() => new[]
    {
        new object[] { new GenerativeVLMOptions(), 1e-4, 0.01 },
        new object[] { new FoundationalVLMOptions(), 1e-4, 0.01 },
        new object[] { new ContrastiveEncoderOptions(), 5e-4, 0.2 },
    };

    [Theory]
    [MemberData(nameof(Families))]
    public void WithoutASetValueOrAPaper_TheDocumentedDefaultApplies(ModelOptions options, double rate, double decay)
    {
        var settings = OwnOptimizer(new Probe(options));
        Assert.Equal(rate, settings.InitialLearningRate);
        Assert.Equal(decay, settings.WeightDecay);
    }

    [Fact]
    public void ThePapersValueWinsOverTheDefault_AndTheUsersOverBoth()
    {
        var paper = OwnOptimizer(new PaperRateProbe(new GenerativeVLMOptions()));
        Assert.Equal(3e-6, paper.InitialLearningRate);
        Assert.Equal(0.07, paper.WeightDecay);

        // Also a value equal to the documented default counts as set.
        var user = OwnOptimizer(new PaperRateProbe(new GenerativeVLMOptions { LearningRate = 1e-4, WeightDecay = 0.0 }));
        Assert.Equal(1e-4, user.InitialLearningRate);
        Assert.Equal(0.0, user.WeightDecay);
    }

    [Fact]
    public void ARateForOnePartOfTheModel_DoesNotTrainTheWholeModel()
        => Assert.Equal(4e-6, OwnOptimizer(new FineTuningRateProbe(new GenerativeVLMOptions())).InitialLearningRate);

    [Fact]
    public void ARecipeOptimizer_TakesTheUsersValues_AndTheDefaultRateWhenThePaperStatesNone()
    {
        var unset = Settings(PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(
            new NoRateRecipeProbe(new GenerativeVLMOptions())));
        Assert.Equal(1e-4, unset.InitialLearningRate);
        Assert.Equal(0.95, unset.Beta2);

        var set = Settings(PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(
            new NoRateRecipeProbe(new GenerativeVLMOptions { LearningRate = 2e-3, WeightDecay = 0.3 })));
        Assert.Equal(2e-3, set.InitialLearningRate);
        Assert.Equal(0.3, set.WeightDecay);
        Assert.Equal(0.95, set.Beta2);
    }

    [Fact]
    public void OptimizerOptionsTheUserPassed_AreKept()
    {
        var options = new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, WeightDecay = 0.4 };
        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            new Probe(new GenerativeVLMOptions { LearningRate = 1e-5, WeightDecay = 0.0 }), options);
        Assert.Equal(0.02, Settings(optimizer).InitialLearningRate);
        Assert.Equal(0.4, Settings(optimizer).WeightDecay);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    public void ARateThatCannotTrain_IsRefused(double rate)
        => Assert.Throws<ArgumentOutOfRangeException>(() => OwnOptimizer(new Probe(new GenerativeVLMOptions { LearningRate = rate })));

    [Fact]
    public void ACopyOfTheOptions_KeepsAnUnsetValueUnset()
    {
        Assert.Null(new GenerativeVLMOptions(new GenerativeVLMOptions()).LearningRate);
        Assert.Equal(1e-4, new GenerativeVLMOptions(new GenerativeVLMOptions { LearningRate = 1e-4 }).LearningRate);
    }
}
