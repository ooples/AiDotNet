using System;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.InstructionTuned;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Tests for how a model's <c>[PaperOptimizer]</c> recipe is selected (#1928).
/// </summary>
/// <remarks>
/// <para>
/// These cover selection, which is the part with branching. That the selected recipe actually
/// produces the paper's optimizer is asserted against REAL model types in the population batch,
/// because a declaration can only be attached to a type at compile time — a synthetic fixture here
/// could not prove that a shipped model is wired.
/// </para>
/// </remarks>
public class PaperOptimizerDefaultsTests
{
    private sealed class Undeclared { }

    [PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 0.1, Momentum = 0.9, WeightDecay = 1e-4,
                    Source = "Synthetic fixture, not a real paper")]
    private sealed class DeclaresSgdMomentum { }

    // A declaration carrying no values at all still identifies the optimizer, which is itself the
    // most consequential part of the recipe -- it decides which algorithm runs.
    [PaperOptimizer(OptimizerKind.Adam, Source = "Synthetic fixture")]
    private sealed class DeclaresOptimizerOnly { }

    [PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 0.5, Source = "Synthetic fixture")]
    private sealed class DeclaresUnspecified { }

    [PaperOptimizer(OptimizerKind.Adam, Source = "Synthetic inherited fixture")]
    private abstract class DeclaringBase { }

    private sealed class InheritingModel : DeclaringBase { }

    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 9e-9, Source = "fixture: default row")]
    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Variant = "Tiny", Source = "fixture: Table 8")]
    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, Variant = "Huge", Source = "fixture: Table 8")]
    private sealed class VariantModel : IPaperOptimizerVariant
    {
        public VariantModel(string? variant) => PaperOptimizerVariant = variant;
        public string? PaperOptimizerVariant { get; }
    }

    private abstract class ClippingProbe : NeuralNetwork<double>
    {
        protected ClippingProbe() : base(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2)) { }

        public void SetOwnNorm(double norm) =>
            Assert.IsType<AiDotNet.NeuralNetworks.Options.NeuralNetworkDefaultOptions>(GetOptions()).MaxGradNorm = norm;

        public Vector<double> Clip(Vector<double> gradient) => ClipGradient(gradient);

        public double[] Clip(double value)
        {
            var input = Tensor<double>.FromVector(new Vector<double>(new[] { value }));
            var gradients = new System.Collections.Generic.List<Tensor<double>> { input };
            ClipGradients(gradients);
            return new[] { ClipGradient(input)[0], ClipGradient(input.ToVector())[0], gradients[0][0] };
        }
    }

    [PaperOptimizer(OptimizerKind.Adam, MaxGradientNorm = 5.0, Source = "Synthetic fixture: clips at 5")]
    private sealed class ClipsAtFive : ClippingProbe { }

    [PaperOptimizer(OptimizerKind.Adam, MaxGradientNorm = 0.0, Source = "Synthetic fixture: does not clip")]
    private sealed class DoesNotClip : ClippingProbe { }

    [PaperOptimizer(OptimizerKind.Adam, Source = "Synthetic fixture: says nothing about clipping")]
    private sealed class SilentOnClipping : ClippingProbe { }

    [Fact]
    public void DisabledNetworkClipping_PreservesTheGradientAndHonorsScopedOverrides()
    {
        var model = new DoesNotClip();
        Assert.NotNull(PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model));
        var gradient = new Vector<double>(new[] { 3.0, 4.0 });
        Assert.Equal(gradient.ToArray(), model.Clip(gradient).ToArray());
        using (model.ScopeMaxGradNormOverride(2.5))
        {
            Assert.Equal(new[] { 1.5, 2.0 }, model.Clip(gradient).ToArray());
        }
        Assert.Equal(gradient.ToArray(), model.Clip(gradient).ToArray());
    }

    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Source = "Synthetic fixture: unstated decay")]
    private sealed class EncoderDefaultsProbe : ClippingProbe
    {
        public AiDotNet.VisionLanguage.Encoders.ContrastiveEncoderOptions Defaults { get; } = new();
        public override ModelOptions GetOptions() => Defaults;
    }

    [Theory]
    [InlineData(null, null, 0.2)]
    [InlineData(0.0, null, 0.0)]
    [InlineData(0.1, 0.3, 0.3)]
    public void AdamWUsesTheModelsDecayOnlyWhenNeitherCallerNorRecipeSpecifyIt(
        double? configured, double? supplied, double expected)
    {
        var model = new EncoderDefaultsProbe();
        model.Defaults.WeightDecay = configured;
        var optimizer = Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model, weightDecayOverride: supplied));
        var options = Assert.IsType<AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.Equal(expected, options.WeightDecay);
    }

    [Theory]
    [InlineData(1, 1e-6)]
    [InlineData(10, 1e-5)]
    [InlineData(100, 1e-4)]
    public void CyclicSchedule_KeepsTheFloorBelowTheScaledPeak(int batch, double expectedFloor)
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            LearningRate = 1e-3,
            MinLearningRate = 1e-4,
            ReferenceBatchSize = 100,
            Schedule = LearningRateSchedulerType.Cyclic,
            StepSize = 10
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;
        var optimizer = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, recipe, batchSizeOverride: batch));
        var options = Assert.IsType<AdamOptimizerOptions<double, object, object>>(optimizer.GetOptions());
        var scheduler = Assert.IsType<CyclicLRScheduler>(options.LearningRateScheduler);
        Assert.Equal(expectedFloor, scheduler.BaseLearningRate, 12);
        Assert.Equal(1e-3 * batch / 100, scheduler.MaxLearningRate, 12);
    }

    private abstract class ContrastiveProbe : ClippingProbe
    {
        protected ContrastiveProbe() => Options = new ContrastiveEncoderOptions();
    }

    [PaperOptimizer(OptimizerKind.AdamW, Source = "Synthetic AdamW with no weight decay stated")]
    private sealed class AdamWWithoutDecay : ContrastiveProbe { }

    [PaperOptimizer(OptimizerKind.AdamW, WeightDecay = 0.05, Source = "Synthetic AdamW with explicit decay")]
    private sealed class AdamWWithDecay : ContrastiveProbe { }

    [PaperOptimizer(OptimizerKind.Adam, Source = "Synthetic Adam without regularization")]
    private sealed class AdamWithoutDecay : ContrastiveProbe { }

    [Fact]
    public void AdamWDecay_UsesOverrideThenOptionsThenPaperThenModelDefault()
    {
        static double Decay(ContrastiveProbe model, double? decayOverride = null)
        {
            var optimizer = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model,
                weightDecayOverride: decayOverride);
            return Assert.IsType<AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer!.GetOptions()).WeightDecay;
        }

        Assert.Equal(0.2, Decay(new AdamWWithoutDecay()));
        var model = new AdamWWithDecay();
        Assert.Equal(0.05, Decay(model));
        Assert.IsType<ContrastiveEncoderOptions>(model.GetOptions()).WeightDecay = 0.08;
        Assert.Equal(0.08, Decay(model));
        Assert.Equal(0.0, Decay(model, 0.0));

        var adam = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(new AdamWithoutDecay());
        Assert.False(Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            adam!.GetOptions()).RegularizationExplicitlySet);
    }

    private static NeuralNetworkArchitecture<double> ImageArchitecture() =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageClassification, NetworkComplexity.Simple,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 8);

    [Theory]
    [InlineData(null, 0.002)]
    [InlineData(0.004, 0.004)]
    public void RegionClip_NativeSgdUsesThePaperUnlessOverridden(double? rate, double expected)
    {
        var options = new RegionCLIPOptions
        {
            LearningRate = rate, UseResNet50Backbone = false, PatchSize = 8,
            VisionEmbeddingDim = 8, TextEmbeddingDim = 8, ProjectionDim = 8, VocabSize = 32,
            NumVisionLayers = 1, NumTextLayers = 1, NumVisionHeads = 2, NumTextHeads = 2,
        };
        using var model = new RegionCLIP<double>(ImageArchitecture(), options);
        var optimizer = Assert.IsType<StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>>(
            model.ResolveTrainingOptimizer());
        Assert.Equal(expected, optimizer.GetCurrentLearningRate());
        // Adam-family callers on the same model do not inherit the SGD rate.
        Assert.Equal(rate ?? 5e-4, PaperOptimizerFactory.LearningRateFor(model, options));
    }

    [Theory]
    [InlineData(double.NaN, 0.0, "LearningRate")]
    [InlineData(double.PositiveInfinity, 0.0, "LearningRate")]
    [InlineData(0.0, 0.0, "LearningRate")]
    [InlineData(-0.01, 0.0, "LearningRate")]
    [InlineData(0.001, double.NaN, "WeightDecay")]
    [InlineData(0.001, double.PositiveInfinity, "WeightDecay")]
    [InlineData(0.001, -0.01, "WeightDecay")]
    public void NativeAdamW_RejectsInvalidOverrides(double rate, double decay, string parameter)
    {
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () => new DFNCLIP<double>(ImageArchitecture(),
            new DFNCLIPOptions { LearningRate = rate, WeightDecay = decay }));
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () => new SigLIP2<double>(ImageArchitecture(),
            new SigLIP2Options { LearningRate = rate, WeightDecay = decay }));
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () => new SmolVLM<double>(ImageArchitecture(),
            new SmolVLMOptions { LearningRate = rate, WeightDecay = decay }));
    }

    [Fact]
    public void UnstatedClipping_DistinguishesTheOptimizerFromTheModelLimit()
    {
        var model = new SilentOnClipping();
        _ = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model);
        Assert.Contains(PaperOptimizerFactory.ReportsFor(model).SelectMany(report => report.Cautions),
            caution => caution.Contains("optimizer's clip only"));
        Assert.Equal(1.0, model.MaxGradNormValue);
    }

    /// <summary>The network and its optimizer both clip and the smaller norm wins, so both follow a stated norm.</summary>
    [Theory]
    [InlineData(typeof(ClipsAtFive), 5.0)]
    [InlineData(typeof(DoesNotClip), 0.0)]
    [InlineData(typeof(SilentOnClipping), 1.0)]
    public void AStatedClippingNorm_IsTheOneTrainingUses(Type type, double norm)
    {
        var model = Assert.IsAssignableFrom<ClippingProbe>(Activator.CreateInstance(type));
        var optimizer = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model);

        Assert.Equal(norm, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(optimizer, model.EffectiveMaxGradNormValue));

        // A norm the model sets itself still applies.
        model.SetOwnNorm(0.5);
        Assert.Equal(norm == 0.0 ? 0.5 : Math.Min(norm, 0.5),
            NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(optimizer, model.EffectiveMaxGradNormValue));
    }

    [Fact]
    public void ModelClippingHelpers_PreserveGradientsDuringHandoff_AndHonorScopedOverrides()
    {
        var model = new ClipsAtFive();
        _ = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model);
        Assert.All(model.Clip(4.0), value => Assert.Equal(4.0, value));
        using (new NeuralNetworkBase<double>.ScopedMaxGradNormOverride(model, 1.0))
            Assert.All(model.Clip(4.0), value => Assert.Equal(1.0, value));
        model.SetOwnNorm(0.5);
        Assert.All(model.Clip(4.0), value => Assert.Equal(0.5, value));
        model.SetOwnNorm(0.0);
        Assert.All(model.Clip(4.0), value => Assert.Equal(4.0, value));
    }

    [Fact]
    public void AModelDeclaringNothing_ResolvesToNoRecipe()
    {
        // The behaviour-neutrality guarantee: with no declaration the factory returns nothing and
        // the call site keeps the optimizer it already constructed. Without this, migrating 592
        // call sites would silently change how every model trains.
        Assert.Null(PaperOptimizerFactory.Find(new Undeclared()));
    }

    [Fact]
    public void ANullModel_IsSafe()
    {
        Assert.Null(PaperOptimizerFactory.Find(null));
    }

    [Fact]
    public void TheDeclaredOptimizerAndItsScalarsAreResolved()
    {
        var recipe = PaperOptimizerFactory.Find(new DeclaresSgdMomentum());

        var resolved = Assert.IsType<PaperOptimizerAttribute>(recipe);
        // The optimizer identity is the point: this model's paper trains with SGD-momentum, and an
        // earlier design would have discarded the whole recipe because the model builds Adam.
        Assert.Equal(OptimizerKind.SgdMomentum, resolved.Optimizer);
        Assert.Equal(0.1, resolved.LearningRate, precision: 12);
        Assert.Equal(0.9, resolved.Momentum, precision: 12);
        Assert.Equal(1e-4, resolved.WeightDecay, precision: 12);
    }

    [Fact]
    public void ARecipeNamingOnlyTheOptimizer_IsStillResolved()
    {
        // Knowing the paper uses Adam rather than AdamW matters even with no numbers attached:
        // AdamW's decoupled decay is applied on every step and is not the same operation as Adam's
        // L2. So a declaration with no scalars is still worth honouring.
        var recipe = PaperOptimizerFactory.Find(new DeclaresOptimizerOnly());

        var resolved = Assert.IsType<PaperOptimizerAttribute>(recipe);
        Assert.Equal(OptimizerKind.Adam, resolved.Optimizer);
        Assert.False(resolved.DeclaresAnyHyperparameter);
    }

    [Fact]
    public void ARecipeLeftUnspecified_IsIgnored()
    {
        // Unspecified names no algorithm, so there is nothing to build; falling through to the
        // caller's default beats guessing.
        Assert.Null(PaperOptimizerFactory.Find(new DeclaresUnspecified()));
    }

    [Theory]
    [InlineData("Tiny", 1e-4)]
    [InlineData("Huge", 5e-5)]
    public void AVariantKeyedRecipe_SelectsTheMatchingRow(string variant, double expected)
    {
        var recipe = PaperOptimizerFactory.Find(new VariantModel(variant));
        var resolved = Assert.IsType<PaperOptimizerAttribute>(recipe);
        Assert.Equal(expected, resolved.LearningRate, precision: 12);
    }

    [Fact]
    public void AVariantWithNoRowOfItsOwn_FallsBackToTheUnkeyedRecipe()
    {
        // Partial population is the expected steady state as sizes get filled in one at a time.
        var recipe = PaperOptimizerFactory.Find(new VariantModel("SomeSizeNobodyDeclared"));
        var resolved = Assert.IsType<PaperOptimizerAttribute>(recipe);
        Assert.Equal(9e-9, resolved.LearningRate, precision: 12);
    }

    [Fact]
    public void AModelExposingNoVariant_UsesTheUnkeyedRecipe()
    {
        var recipe = PaperOptimizerFactory.Find(new VariantModel(null));
        var resolved = Assert.IsType<PaperOptimizerAttribute>(recipe);
        Assert.Equal(9e-9, resolved.LearningRate, precision: 12);
    }

    [Fact]
    public void InheritedDeclaration_IsResolvedAtRuntime()
    {
        var recipe = PaperOptimizerFactory.Find(new InheritingModel());
        var resolved = Assert.IsType<PaperOptimizerAttribute>(recipe);
        Assert.Equal(OptimizerKind.Adam, resolved.Optimizer);
    }

    [Fact]
    public void UnsetIsNaN_SoAnExplicitZeroIsDistinguishable()
    {
        // The case that matters most. A paper specifying plain Adam declares WeightDecay = 0 and it
        // must stick, because AdamW's own default is 0.01 applied to every parameter on every step.
        // Encoding unset as 0 would silently drop exactly that declaration.
        var zero = new PaperOptimizerAttribute(OptimizerKind.Adam) { WeightDecay = 0.0 };
        var unset = new PaperOptimizerAttribute(OptimizerKind.Adam);

        Assert.True(zero.DeclaresAnyHyperparameter);
        Assert.False(unset.DeclaresAnyHyperparameter);
        Assert.True(double.IsNaN(unset.WeightDecay));
    }

    [Fact]
    public void ScheduleAndClippingArePartOfTheRecipe()
    {
        // The schedule is not an implementation detail: a post-LN transformer without warmup
        // diverges at the same learning rate that works with it. Declaring the rate while dropping
        // the schedule reproduces neither.
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Schedule = LearningRateSchedulerType.LinearWarmup,
            WarmupSteps = 4000,
            MaxGradientNorm = 1.0,
        };

        Assert.True(recipe.DeclaresAnyHyperparameter);
        Assert.Equal(LearningRateSchedulerType.LinearWarmup, recipe.Schedule);
        Assert.Equal(4000, recipe.WarmupSteps);
        Assert.Equal(1.0, recipe.MaxGradientNorm, precision: 12);
    }

    [Theory]
    [InlineData(OptimizerKind.Adam)]
    [InlineData(OptimizerKind.AdamW)]
    [InlineData(OptimizerKind.Sgd)]
    [InlineData(OptimizerKind.SgdMomentum)]
    [InlineData(OptimizerKind.Adam8Bit)]
    [InlineData(OptimizerKind.RmsProp)]
    [InlineData(OptimizerKind.Adagrad)]
    [InlineData(OptimizerKind.Adadelta)]
    [InlineData(OptimizerKind.Adamax)]
    [InlineData(OptimizerKind.Nadam)]
    [InlineData(OptimizerKind.Lamb)]
    [InlineData(OptimizerKind.Lion)]
    [InlineData(OptimizerKind.LBfgs)]
    [InlineData(OptimizerKind.ScaledAdam)]
    public void EveryDeclaredOptimizerKind_ConstructsItsRealImplementation(OptimizerKind kind)
    {
        var recipe = new PaperOptimizerAttribute(kind) { Source = "Synthetic fixture" };
        var model = new Mock<IFullModel<double, object, object>>().Object;
        Type expectedType = kind switch
        {
            OptimizerKind.Adam => typeof(AdamOptimizer<double, object, object>),
            OptimizerKind.AdamW => typeof(AdamWOptimizer<double, object, object>),
            OptimizerKind.Sgd => typeof(StochasticGradientDescentOptimizer<double, object, object>),
            OptimizerKind.SgdMomentum => typeof(MomentumOptimizer<double, object, object>),
            OptimizerKind.Adam8Bit => typeof(Adam8BitOptimizer<double, object, object>),
            OptimizerKind.RmsProp => typeof(RootMeanSquarePropagationOptimizer<double, object, object>),
            OptimizerKind.Adagrad => typeof(AdagradOptimizer<double, object, object>),
            OptimizerKind.Adadelta => typeof(AdaDeltaOptimizer<double, object, object>),
            OptimizerKind.Adamax => typeof(AdaMaxOptimizer<double, object, object>),
            OptimizerKind.Nadam => typeof(NadamOptimizer<double, object, object>),
            OptimizerKind.Lamb => typeof(LAMBOptimizer<double, object, object>),
            OptimizerKind.Lion => typeof(LionOptimizer<double, object, object>),
            OptimizerKind.LBfgs => typeof(LBFGSOptimizer<double, object, object>),
            OptimizerKind.ScaledAdam => typeof(ScaledAdamOptimizer<double, object, object>),
            _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, null),
        };

        var optimizer = PaperOptimizerFactory.CreateFromRecipe(model, recipe);

        Assert.IsType(expectedType, optimizer);
    }

    [Fact]
    public void NesterovRecipe_ConstructsNesterovImplementation()
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.SgdMomentum)
        {
            Source = "Synthetic fixture",
            UseNesterov = true,
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;

        var optimizer = PaperOptimizerFactory.CreateFromRecipe(model, recipe);

        Assert.IsType<NesterovAcceleratedGradientOptimizer<double, object, object>>(optimizer);
    }

    [Fact]
    public void CosineSchedule_UsesTheLearningRateScaledToTheConfiguredBatch()
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            LearningRate = 0.0064,
            ReferenceBatchSize = 4096,
            Schedule = LearningRateSchedulerType.CosineAnnealing,
            MinLearningRate = 0,
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;

        var optimizer = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, recipe, batchSizeOverride: 32));
        var options = Assert.IsType<AdamOptimizerOptions<double, object, object>>(optimizer.GetOptions());
        optimizer.BeginTrainingRun(steps: 500, epochs: 5);
        var scheduler = Assert.IsType<CosineAnnealingLRScheduler>(options.LearningRateScheduler);
        Assert.Equal(500, scheduler.TMax);
        double expected = recipe.LearningRate * 32 / recipe.ReferenceBatchSize;

        Assert.Equal(32, options.BatchSize);
        Assert.Equal(expected, options.InitialLearningRate, precision: 12);
        Assert.Equal(expected, scheduler.CurrentLearningRate, precision: 12);
        Assert.Equal(expected, optimizer.GetCurrentLearningRate(), precision: 12);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(16)]
    public void CyclicSchedule_KeepsItsRangeWhenTheScaledPeakReachesTheFloor(int batch)
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            LearningRate = 0.01, MinLearningRate = 0.0025, ReferenceBatchSize = 64,
            Schedule = LearningRateSchedulerType.Cyclic, StepSize = 4,
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;
        var optimizer = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, recipe, batchSizeOverride: batch));
        var options = Assert.IsType<AdamOptimizerOptions<double, object, object>>(optimizer.GetOptions());
        var scheduler = Assert.IsType<CyclicLRScheduler>(options.LearningRateScheduler);
        Assert.Equal(recipe.MinLearningRate * batch / 64, scheduler.BaseLearningRate, 12);
        Assert.Equal(recipe.LearningRate * batch / 64, scheduler.GetLearningRateAtStep(scheduler.StepSizeUp), 12);
    }

    // The optimizer options' default BatchSize (32) is not a batch any model trains at; scaling to it cut TorToise's
    // 1e-4 to 3.1e-6 and Time-MoE's 1e-3 to 3.1e-5, and neither could then memorize a sample.
    // Mutation: scale to options.BatchSize again when no batch is stated.
    [Fact]
    public void NoStatedBatch_KeepsThePapersRate()
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture",
            LearningRate = 0.0064,
            ReferenceBatchSize = 4096,
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;

        var optimizer = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, recipe));
        var options = Assert.IsType<AdamOptimizerOptions<double, object, object>>(optimizer.GetOptions());

        Assert.Equal(recipe.LearningRate, options.InitialLearningRate, precision: 12);
        Assert.Equal(recipe.LearningRate, optimizer.GetCurrentLearningRate(), precision: 12);
    }

    [Fact]
    public void ExponentialSchedule_PreservesDeclaredMinimumLearningRate()
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture",
            LearningRate = 0.1,
            Schedule = LearningRateSchedulerType.Exponential,
            DecayRate = 0.5,
            MinLearningRate = 0.02,
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;

        var optimizer = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, recipe));
        var options = Assert.IsType<AdamOptimizerOptions<double, object, object>>(optimizer.GetOptions());
        var scheduler = Assert.IsType<ExponentialLRScheduler>(options.LearningRateScheduler);

        Assert.Equal(0.02, scheduler.GetLearningRateAtStep(100), precision: 12);
    }

    /// <summary>
    /// The rate the optimizer uses after so many batches or epochs, for shipped recipes that state an interval. The
    /// expected values were printed by PyTorch 2.9.1: StepLR for the epoch recipes, a scheduler stepped every 15 updates
    /// for Nougat (as its authors' code does), and TensorFlow's exponential_decay formula in a LambdaLR for TabNet.
    /// </summary>
    [Theory]
    [InlineData(typeof(AiDotNet.Finance.Graph.STGNN<double>), new[] { 0, 4, 5, 14, 30 },
        new[] { 0.001, 0.001, 0.0007, 0.00049, 0.00011764899999999998 })]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.Crossformer<double>), new[] { 0, 1, 2, 5, 30 },
        new[] { 0.001, 0.001, 0.00098, 0.0009603999999999999, 0.0007385691026454036 })]
    [InlineData(typeof(AiDotNet.NeuralNetworks.MobileNetV3Network<double>), new[] { 0, 2, 3, 8, 30 },
        new[] { 0.1, 0.1, 0.099, 0.09801, 0.09043820750088044 })]
    [InlineData(typeof(AiDotNet.Document.PixelToSequence.Nougat<double>), new[] { 0, 14, 15, 1500, 80000 },
        new[] { 5e-05, 5e-05, 4.9980000000000006e-05, 4.803908754086383e-05, 7.5e-06 })]
    [InlineData(typeof(AiDotNet.NeuralNetworks.Tabular.TabNetNetwork<double>), new[] { 0, 1, 20, 200, 1200 },
        new[] { 0.02, 0.01996436429096216, 0.019299221902396354, 0.013999999999999999, 0.0023529799999999993 })]
    public void DecayInterval_GivesTheRatesOfTheOriginal(Type model, int[] steps, double[] expected)
    {
        var recipe = Assert.Single(
            model.GetCustomAttributes(typeof(PaperOptimizerAttribute), inherit: false).Cast<PaperOptimizerAttribute>());
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(new Mock<IFullModel<double, object, object>>().Object, recipe));

        int taken = 0;
        for (int i = 0; i < steps.Length; i++)
        {
            for (; taken < steps[i]; taken++)
            {
                if (recipe.ScheduleStepMode == SchedulerStepMode.StepPerEpoch) optimizer.OnEpochEnd();
                else optimizer.OnBatchEnd();
            }

            double rate = optimizer.GetCurrentLearningRate();
            Assert.True(Math.Abs(rate - expected[i]) <= expected[i] * 1e-10,
                $"{model.Name} after {steps[i]}: {rate:R}, expected {expected[i]:R}");
        }
    }

    [Theory]
    [InlineData(LearningRateSchedulerType.OneCycle)]
    [InlineData(LearningRateSchedulerType.NoamHoldAnnealing)]
    public void ScheduleWithItsOwnWarmup_UsesTheDeclaredOne_AndRampsOnce(LearningRateSchedulerType schedule)
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture", LearningRate = 0.1, Schedule = schedule, WarmupFraction = 0.1, DecayRate = 0.5,
        };
        var optimizer = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(new Mock<IFullModel<double, object, object>>().Object, recipe));
        var options = Assert.IsType<AdamOptimizerOptions<double, object, object>>(optimizer.GetOptions());
        const int run = 300;
        optimizer.BeginTrainingRun(steps: run, epochs: 3);
        int warmup = (int)Math.Round(run * 0.1);

        if (schedule == LearningRateSchedulerType.OneCycle)
        {
            var oneCycle = Assert.IsType<OneCycleLRScheduler>(options.LearningRateScheduler);
            Assert.Equal((double)warmup / run, oneCycle.PctStart, precision: 12);
        }
        else
        {
            Assert.Equal(warmup, Assert.IsType<NoamHoldAnnealingScheduler>(options.LearningRateScheduler).WarmupSteps);
        }
    }

    [Fact]
    public void WarmupAndExponentialSchedule_AreComposedRatherThanDroppingWarmup()
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture",
            LearningRate = 0.1,
            Schedule = LearningRateSchedulerType.Exponential,
            WarmupSteps = 5,
            DecayRate = 0.9,
        };

        var scheduler = PaperOptimizerFactory.BuildScheduler(recipe, recipe.LearningRate);
        var sequential = Assert.IsType<SequentialLRScheduler>(scheduler);

        Assert.IsType<LinearWarmupScheduler>(sequential.Schedulers[0]);
        Assert.IsType<ExponentialLRScheduler>(sequential.Schedulers[1]);
    }

    [Fact]
    public void InvalidOrUnsupportedSchedule_IsSurfaced()
    {
        var missingDecay = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture",
            Schedule = LearningRateSchedulerType.Exponential,
        };
        var unsupported = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture",
            Schedule = LearningRateSchedulerType.Lambda,
        };

        Assert.Throws<ArgumentException>(() => PaperOptimizerFactory.BuildScheduler(missingDecay, 0.1));
        Assert.Throws<NotSupportedException>(() => PaperOptimizerFactory.BuildScheduler(unsupported, 0.1));
    }

    [Fact]
    public void PaperControlledAdaptiveValues_DoNotDriftAfterConstruction()
    {
        var adamRecipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            Source = "Synthetic fixture",
            Beta1 = 0.8,
        };
        var adadeltaRecipe = new PaperOptimizerAttribute(OptimizerKind.Adadelta)
        {
            Source = "Synthetic fixture",
            Rho = 0.91,
        };
        var model = new Mock<IFullModel<double, object, object>>().Object;

        var adam = Assert.IsType<AdamOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, adamRecipe));
        var adadelta = Assert.IsType<AdaDeltaOptimizer<double, object, object>>(
            PaperOptimizerFactory.CreateFromRecipe(model, adadeltaRecipe));
        var adamOptions = Assert.IsType<AdamOptimizerOptions<double, object, object>>(adam.GetOptions());
        var adadeltaOptions = Assert.IsType<AdaDeltaOptimizerOptions<double, object, object>>(adadelta.GetOptions());

        Assert.False(adamOptions.UseAdaptiveBetas);
        Assert.False(adadeltaOptions.UseAdaptiveRho);
    }
}
