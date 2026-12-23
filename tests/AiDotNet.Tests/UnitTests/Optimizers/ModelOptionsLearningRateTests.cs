using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Foundational;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.Grounding;
using AiDotNet.VisionLanguage.Reasoning;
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
        new object[] { new ViTOptions(), 1e-4, 0.05 },
        new object[] { new GroundedSAM2Options(), 1e-4, 1e-4 },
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
        Assert.Null(new DINOv2Options(new DINOv2Options()).WeightDecay);
        Assert.Equal(0.3, new DINOv2Options(new DINOv2Options { WeightDecay = 0.3 }).WeightDecay);
        Assert.Null(new GroundedSAM2Options(new GroundedSAM2Options()).LearningRate);
        Assert.Equal(2e-5, new GroundedSAM2Options(new GroundedSAM2Options { LearningRate = 2e-5 }).LearningRate);
    }

    [Fact]
    public void SpeechOptions_KnowWhetherARateWasSet_AlsoInACopy()
    {
        var unset = new FastSpeechOptions(new FastSpeechOptions());
        Assert.Null(unset.SetLearningRate);
        Assert.Null(unset.SetWeightDecay);
        Assert.Null(unset.SetNoamSchedule(4000));
        Assert.Equal(1e-4, unset.LearningRate);
        Assert.Equal(0.01, unset.WeightDecay);

        // Also a value equal to the default counts as set.
        var set = new FastSpeechOptions(new FastSpeechOptions { LearningRate = 1e-4, WeightDecay = 0.01 });
        Assert.Equal(1e-4, set.SetLearningRate);
        Assert.Equal(0.01, set.SetWeightDecay);
    }

    [Fact]
    public void ARateSetUnderANoamSchedule_IsItsPeak()
    {
        const int Warmup = 40;
        var schedule = new FastSpeechOptions { LearningRate = 3e-3 }.SetNoamSchedule(Warmup)
            ?? throw new InvalidOperationException("No schedule was built.");
        double peak = 0.0;
        for (int step = 0; step < 3 * Warmup; step++) peak = Math.Max(peak, schedule.Step());
        Assert.Equal(3e-3, peak, 12);
    }

    [Fact]
    public void TabNet_TrainsWithTheRateAndDecayOfItsOptions()
    {
        TabNetNetwork<double> Build(TabNetOptions<double>? options) => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1), options);
        GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>> Options(TabNetNetwork<double> model)
            => Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
                model.ResolveTrainingOptimizer().GetOptions());

        Assert.Equal(0.02, Options(Build(null)).InitialLearningRate);

        var set = Options(Build(new TabNetOptions<double> { LearningRate = 0.005, LearningRateDecayRate = 0.5, LearningRateDecaySteps = 2 }));
        Assert.Equal(0.005, set.InitialLearningRate);
        var schedule = Assert.IsType<ExponentialLRScheduler>(set.LearningRateScheduler);
        // Halved over two steps, smoothly: 0.005 * 0.5^(step / 2), as the authors' tf.train.exponential_decay.
        foreach (double expected in new[] { 0.0035355339059327377, 0.0025, 0.0017677669529663688, 0.00125 })
            Assert.Equal(expected, schedule.Step(), 12);
    }

    [PaperOptimizer(OptimizerKind.Muon, LearningRate = 1e-4, WeightDecay = 0.1, Momentum = 0.9, Beta1 = 0.8, Beta2 = 0.9,
        Epsilon = 1e-6, Source = "Test recipe: Muon.")]
    private sealed class MuonRecipeProbe(ModelOptions options) : Probe(options);

    private static MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> MuonSettings(object? optimizer)
        => Assert.IsType<MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            Assert.IsType<MuonOptimizer<double, Tensor<double>, Tensor<double>>>(optimizer).GetOptions());

    [Fact]
    public void AMuonRecipe_BuildsMuonWithItsValues_AndTheUsersWin()
    {
        var paper = MuonSettings(PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(
            new MuonRecipeProbe(new GenerativeVLMOptions())));
        Assert.Equal(1e-4, paper.InitialLearningRate);
        Assert.Equal(0.1, paper.WeightDecay);
        Assert.Equal(0.9, paper.Momentum);
        Assert.Equal(0.8, paper.AuxiliaryBeta1);
        Assert.Equal(0.9, paper.AuxiliaryBeta2);
        Assert.Equal(1e-6, paper.Epsilon);
        // Every hidden matrix is orthogonalized, as in Moonlight, whatever its size.
        Assert.Equal(int.MaxValue, paper.MaxOrthogonalizedVocabDim);

        var user = MuonSettings(PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(
            new MuonRecipeProbe(new GenerativeVLMOptions { LearningRate = 3e-5, WeightDecay = 0.2 })));
        Assert.Equal(3e-5, user.InitialLearningRate);
        Assert.Equal(0.2, user.WeightDecay);
    }

    [Fact]
    public void KimiVL_TrainsWithMuon_AtTheRateAndDecayOfItsOptions()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 8);
        KimiVLOptions Tiny() => new()
        {
            ImageSize = 32, MaxVisualTokens = 16, VisionDim = 8, DecoderDim = 8, NumVisionLayers = 1, NumDecoderLayers = 1,
            NumHeads = 1, VocabSize = 128, MaxSequenceLength = 16,
        };
        static object? OptimizerOf(object model)
            => model.GetType().GetField("_optimizer", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)?.GetValue(model);

        var paper = MuonSettings(OptimizerOf(new KimiVL<double>(architecture, Tiny())));
        Assert.Equal(0.1, paper.WeightDecay);
        Assert.Equal(0.95, paper.Momentum);

        var options = Tiny();
        options.LearningRate = 2e-5;
        options.WeightDecay = 0.05;
        var user = MuonSettings(OptimizerOf(new KimiVLThinking<double>(architecture, new KimiVLThinkingOptions
        {
            ImageSize = 32, MaxVisualTokens = 16, VisionDim = 8, DecoderDim = 8, NumVisionLayers = 1, NumDecoderLayers = 1,
            NumHeads = 1, VocabSize = 128, MaxSequenceLength = 16, LearningRate = 2e-5, WeightDecay = 0.05,
        })));
        Assert.Equal(2e-5, user.InitialLearningRate);
        Assert.Equal(0.05, user.WeightDecay);
        Assert.Equal(2e-5, MuonSettings(OptimizerOf(new KimiVL<double>(architecture, options))).InitialLearningRate);
    }

    [Fact]
    public void Florence2_RejectsARateThatCannotTrain()
        => Assert.Throws<ArgumentException>(() => new Florence2Options { LearningRate = double.NaN }.Validate());
}
