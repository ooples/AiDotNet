using System.Linq;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// The GAN's generator step runs on the generator's fused session (#1804). With compilation on every generator step
/// must run fused and both networks, and the generator's BatchNorm running statistics, must land where the eager
/// iterations put them. The discriminator trains between generator steps, so a plan that kept the discriminator's
/// first weights, or the first batch of noise, would diverge here.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class GanFusedTrainingTests
{
    // The fused plan takes Adam's beta1, beta2 and epsilon as float, so double training drifts from the eager step
    // by a few 1e-8 of the parameter scale per step; a step on stale data moves weights by far more.
    private const double Tolerance = 1e-5;
    private const int Batch = 4;

    private static GenerativeAdversarialNetwork<double> Build()
    {
        var generator = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Generative, inputSize: 8, outputSize: 4,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(16, (IActivationFunction<double>)new LeakyReLUActivation<double>()),
                new BatchNormalizationLayer<double>(),
                new DenseLayer<double>(4, (IActivationFunction<double>)new TanhActivation<double>()),
            });
        var discriminator = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.BinaryClassification, inputSize: 4, outputSize: 1,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(16, (IActivationFunction<double>)new LeakyReLUActivation<double>()),
                new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()),
            });
        // Adam at lr 1e-3 for both networks: the GAN's own optimizers now drive its steps (#3019), and the GAN default
        // (lr 2e-4) moves a weight by under 1e-3 in the four steps below, too little to tell a stale step apart.
        var gan = new GenerativeAdversarialNetwork<double>(generator, discriminator, InputType.OneDimensional,
            generatorOptimizer: Adam(), discriminatorOptimizer: Adam());
        // Resolve lazily shaped layers with plain forwards: a warm-up Train would give each copy optimizer moments
        // built from its own initial weights, which SetParameters does not carry to the twin.
        Net(gan.Generator).Predict(Data(8, 0));
        Net(gan.Discriminator).Predict(Data(4, 100));
        return gan;
    }

    private static AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam() =>
        new(null, new AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3 });

    private static Tensor<double> Data(int width, int step)
    {
        var tensor = new Tensor<double>([Batch, width]);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = Math.Sin(0.37 * i + 1.3 * step);
        return tensor;
    }

    private static NeuralNetworkBase<double> Net(INeuralNetworkModel<double> model) => (NeuralNetworkBase<double>)model;

    private static double[] RunningStatistics(GenerativeAdversarialNetwork<double> gan)
    {
        var values = new List<double>();
        foreach (var layer in Net(gan.Generator).Layers)
        {
            if (layer is not LayerBase<double> concrete) continue;
            foreach (var (_, buffer) in concrete.GetRegisteredBuffers())
                for (int i = 0; i < buffer.Length; i++) values.Add(buffer[i]);
        }
        return values.ToArray();
    }

    private sealed record RunResult(Vector<double> Generator, Vector<double> Discriminator, double[] Statistics, int FusedSteps, int EagerSteps);

    private static RunResult Run(GenerativeAdversarialNetwork<double> gan, bool compile)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            for (int step = 1; step <= 4; step++) gan.Train(Data(8, step), Data(4, 100 + step));
            var generator = Net(gan.Generator);
            return new RunResult(generator.GetParameters(), Net(gan.Discriminator).GetParameters(), RunningStatistics(gan),
                generator.CustomFusedStepCount, generator.CustomEagerStepCount);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ChangedPenalty_RunsNestedGradientsOnTapeAndKeepsTheOptimizerStep()
    {
        await Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            using var gan = Build();
            ICompiledTrainingPlanIntrospection<double> RunStep(int step)
            {
                gan.Train(Data(8, step), Data(4, 100 + step));
                var plan = Assert.IsAssignableFrom<ICompiledTrainingPlanIntrospection<double>>(
                    Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(gan.Discriminator)));
                Assert.Equal(step, plan.OptimizerStep);
                return plan;
            }

            var first = RunStep(1);
            var generator = Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(gan.Generator));
            gan.EnableGradientPenalty(false);
            Assert.Same(first, RunStep(2));
            Assert.Equal(0, gan.Discriminator.CustomOutsidePlanStepCount);
            gan.EnableGradientPenalty(true, 2.0);
            Assert.Same(first, RunStep(3));
            gan.EnableGradientPenalty(true);
            Assert.Same(first, RunStep(4));
            gan.EnableGradientPenalty(true, 5.0);
            Assert.Same(first, RunStep(5));
            Assert.Equal(3, gan.Discriminator.CustomOutsidePlanStepCount);
            gan.EnableGradientPenalty(false);
            Assert.Same(first, RunStep(6));
            Assert.Equal(3, gan.Discriminator.CustomOutsidePlanStepCount);
            Assert.Equal(3, gan.Discriminator.CustomFusedStepCount);
            Assert.Same(generator, Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(gan.Generator)));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ChangedFeatureMatching_KeepsTheOptimizerAndReplaysMatchingObjectives(bool conditional)
    {
        await Task.Yield();
        GenerativeAdversarialNetwork<double> Make()
        {
            if (!conditional) return Build();
            var gan = BuildConditional();
            gan.Generator.Predict(Data(9, 0));
            gan.Discriminator.Predict(Data(7, 0));
            return gan;
        }

        using var eager = Make();
        using var compiled = Make();
        compiled.Generator.SetParameters(eager.Generator.GetParameters());
        compiled.Discriminator.SetParameters(eager.Discriminator.GetParameters());

        double Step(GenerativeAdversarialNetwork<double> gan, int step)
        {
            switch (step)
            {
                case 1:
                    gan.EnableFeatureMatching();
                    gan.FeatureMatchingLayers = new[] { 0 };
                    break;
                case 3:
                    gan.FeatureMatchingWeight = 0;
                    break;
                case 4:
                    gan.FeatureMatchingWeight = 1;
                    gan.AuxiliaryLossWeight = 0.5;
                    break;
                case 5:
                    gan.AuxiliaryLossWeight = 1;
                    gan.FeatureMatchingLayers![0] = -1;
                    break;
                case 6:
                    gan.UseAuxiliaryLoss = false;
                    break;
                case 7:
                    gan.UseAuxiliaryLoss = true;
                    gan.FeatureMatchingLayers![0] = 0;
                    break;
            }
            var real = Data(4, 100 + step);
            return gan is ConditionalGAN<double> cgan
                ? cgan.TrainStep(real, OneHot(3, step), Data(6, step)).generatorLoss
                : gan.TrainStep(real, Data(8, step)).generatorLoss;
        }

        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = false });
            var reference = new List<(double Loss, double[] Weights)>();
            for (int step = 1; step <= 7; step++)
                reference.Add((Step(eager, step), eager.Generator.GetParameters().ToArray()));

            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            var plans = new List<object>();
            for (int step = 1; step <= 7; step++)
            {
                double loss = Step(compiled, step);
                var plan = Assert.IsAssignableFrom<ICompiledTrainingPlanIntrospection<double>>(
                    Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(compiled.Generator)));
                if (!plans.Any(known => ReferenceEquals(known, plan))) plans.Add(plan);
                // Steps 5 and 6 change the layers and switch the term off; step 7 returns to the first plan.
                Assert.Same(plans[step switch { 5 => 1, 6 => 2, _ => 0 }], plan);
                Assert.Equal(step, plan.OptimizerStep);
                Assert.InRange(Math.Abs(reference[step - 1].Loss - loss), 0, Tolerance);
                Assert.InRange(Worst(reference[step - 1].Weights, compiled.Generator.GetParameters().ToArray()), 0, Tolerance);
            }

            // The weights are inputs of the plan; other layers and switching the term off compile one plan each.
            Assert.Equal(3, plans.Count);
            Assert.Equal(0, compiled.Generator.CustomOutsidePlanStepCount);
            Assert.Equal(7, compiled.Generator.CustomFusedStepCount);
            Assert.Equal(0, compiled.Generator.CustomEagerStepCount);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
        }
    }

    private static double Worst(IReadOnlyList<double> a, IReadOnlyList<double> b)
    {
        Assert.Equal(a.Count, b.Count);
        double worst = 0.0;
        for (int i = 0; i < a.Count; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        return worst;
    }

    [Fact(Timeout = 120000)]
    public async Task GeneratorSteps_RunFused_AndTakeTheEagerIteration()
    {
        await Task.Yield();
        var gan = Build();
        var twin = Build();
        Net(twin.Generator).SetParameters(Net(gan.Generator).GetParameters());
        Net(twin.Discriminator).SetParameters(Net(gan.Discriminator).GetParameters());
        var before = Net(gan.Generator).GetParameters();

        int priorFused = Net(gan.Generator).CustomFusedStepCount, priorEager = Net(gan.Generator).CustomEagerStepCount;
        int twinFused = Net(twin.Generator).CustomFusedStepCount, twinEager = Net(twin.Generator).CustomEagerStepCount;
        var eager = Run(gan, compile: false);
        var fused = Run(twin, compile: true);

        Assert.Equal(priorFused, eager.FusedSteps);
        Assert.Equal(priorEager + 4, eager.EagerSteps);
        Assert.Equal(twinEager, fused.EagerSteps);
        Assert.Equal(twinFused + 4, fused.FusedSteps);

        double moved = Worst(eager.Generator.ToArray(), before.ToArray());
        Assert.True(moved > 100 * Tolerance, $"training barely moved the generator ({moved:G6}).");
        double generator = Worst(eager.Generator.ToArray(), fused.Generator.ToArray());
        double discriminator = Worst(eager.Discriminator.ToArray(), fused.Discriminator.ToArray());
        double statistics = Worst(eager.Statistics, fused.Statistics);
        Assert.True(generator <= Tolerance, $"fused generator diverged from eager by {generator:G6}.");
        Assert.True(discriminator <= Tolerance, $"fused discriminator diverged from eager by {discriminator:G6}.");
        Assert.True(statistics <= Tolerance, $"fused running statistics diverged from eager by {statistics:G6}.");
    }

    [Fact(Timeout = 120000)]
    public async Task GeneratedSamplesForTheDiscriminator_LeaveTheRunningStatisticsToTheGeneratorStep()
    {
        // The discriminator's samples come from a forward that must not advance the generator's running statistics:
        // one iteration advances them exactly as one training-mode forward does.
        await Task.Yield();
        var gan = Build();
        var statisticsBefore = RunningStatistics(gan);
        var generator = Net(gan.Generator);
        generator.ForwardForTrainingDetached(Data(8, 7));
        Assert.Equal(statisticsBefore, RunningStatistics(gan));
    }

    private static Tensor<double> OneHot(int classes, int step)
    {
        var tensor = new Tensor<double>([Batch, classes]);
        for (int r = 0; r < Batch; r++) tensor[r, (r + step) % classes] = 1.0;
        return tensor;
    }

    private static ConditionalGAN<double> BuildConditional() => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple, inputSize: 9, outputSize: 4),
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Simple, inputSize: 4, outputSize: 1),
        numConditionClasses: 3,
        InputType.OneDimensional);

    [Fact(Timeout = 120000)]
    public async Task ConditionalGanSteps_RunFused_AndReadEachStepsSamplesAndConditions()
    {
        // Both steps read the class conditions from their step's data: the discriminator its packed samples and
        // conditions, the generator the tail of its own input. A plan that read them from the first step's host tensors
        // would train every later step against the first step's classes.
        await Task.Yield();
        ConditionalGAN<double> Make()
        {
            var gan = BuildConditional();
            gan.Generator.Predict(Data(9, 0));
            gan.Discriminator.Predict(Data(7, 0));
            return gan;
        }
        using var cgan = Make();
        using var twin = Make();
        twin.Generator.SetParameters(cgan.Generator.GetParameters());
        twin.Discriminator.SetParameters(cgan.Discriminator.GetParameters());
        var before = cgan.Generator.GetParameters();

        Action<int> Steps(ConditionalGAN<double> gan) => s => gan.TrainStep(Data(4, 100 + s), OneHot(3, s), Data(6, s));
        var eager = RunSteps(cgan.Generator, cgan.Discriminator, Steps(cgan), compile: false);
        var fused = RunSteps(twin.Generator, twin.Discriminator, Steps(twin), compile: true);
        AssertFusedMatchesEager("ConditionalGAN", 2, eager, fused, before);
    }
    private static Tensor<float> FloatData(int width, int step)
    {
        var tensor = new Tensor<float>([Batch, width]);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = (float)Math.Sin(0.37 * i + 1.3 * step);
        return tensor;
    }

    [Fact(Timeout = 120000)]
    public async Task WganGeneratorSteps_RunFused_AndTrainTheGenerator()
    {
        // WGAN draws its generator noise from the unseeded engine generator, so two runs cannot be compared; every
        // generator step must still run fused and move the generator. Float: the plan's fused RMSprop (Arjovsky et
        // al. 2017's optimizer) is float-only.
        await Task.Yield();
        var wgan = new WGAN<float>(
            generatorArchitecture: new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 4),
            criticArchitecture: new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1),
            inputType: InputType.OneDimensional);
        wgan.TrainStep(FloatData(4, 0), FloatData(8, 1));
        var generator = (NeuralNetworkBase<float>)wgan.Generator;
        var before = generator.GetParameters();
        int fused0 = generator.CustomFusedStepCount, eager0 = generator.CustomEagerStepCount;
        // The paper's five critic iterations per generator step (Arjovsky et al. 2017, Algorithm 1).
        var critic = (NeuralNetworkBase<float>)wgan.Critic;
        int criticFused0 = critic.CustomFusedStepCount, criticEager0 = critic.CustomEagerStepCount;
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<float>.Invalidate();
            for (int step = 1; step <= 3; step++) wgan.TrainStep(FloatData(4, step), FloatData(8, 10 + step));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<float>.Invalidate();
        }

        Assert.Equal(3, generator.CustomFusedStepCount - fused0);
        Assert.Equal(3 * 5, critic.CustomFusedStepCount - criticFused0);
        Assert.Equal(0, critic.CustomEagerStepCount - criticEager0);
        Assert.Equal(0, generator.CustomEagerStepCount - eager0);
        var after = generator.GetParameters();
        double moved = 0.0;
        for (int i = 0; i < after.Length; i++) moved = Math.Max(moved, Math.Abs(after[i] - before[i]));
        Assert.True(moved > 0, "the fused generator steps did not move the generator.");
    }

    private static NeuralNetworkArchitecture<double> DenseNet(NeuralNetworkTaskType task, int input, int hidden, int output,
        IActivationFunction<double> head) => new(
        inputType: InputType.OneDimensional, taskType: task, inputSize: input, outputSize: output,
        layers: new List<ILayer<double>>
        {
            new DenseLayer<double>(hidden, (IActivationFunction<double>)new LeakyReLUActivation<double>()),
            new DenseLayer<double>(output, head),
        });

    // Runs four adversarial steps under one compilation setting and reports both networks and the fused/eager
    // step counts the steps added to each.
    private static (Vector<double> First, Vector<double> Second, int Fused, int Eager) RunSteps(
        NeuralNetworkBase<double> first, NeuralNetworkBase<double> second, Action<int> step, bool compile)
    {
        var original = TensorCodecOptions.Current;
        int fused0 = first.CustomFusedStepCount + second.CustomFusedStepCount;
        int eager0 = first.CustomEagerStepCount + second.CustomEagerStepCount;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            for (int s = 1; s <= 4; s++) step(s);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
        return (first.GetParameters(), second.GetParameters(),
            first.CustomFusedStepCount + second.CustomFusedStepCount - fused0,
            first.CustomEagerStepCount + second.CustomEagerStepCount - eager0);
    }

    private static void AssertFusedMatchesEager(string name, int stepsPerIteration,
        (Vector<double> First, Vector<double> Second, int Fused, int Eager) eager,
        (Vector<double> First, Vector<double> Second, int Fused, int Eager) fused, Vector<double> firstBefore)
    {
        Assert.Equal(0, eager.Fused);
        Assert.Equal(4 * stepsPerIteration, eager.Eager);
        Assert.Equal(0, fused.Eager);
        Assert.Equal(4 * stepsPerIteration, fused.Fused);
        double moved = Worst(eager.First.ToArray(), firstBefore.ToArray());
        Assert.True(moved > 10 * Tolerance, $"{name}: training barely moved the first network ({moved:G6}).");
        double first = Worst(eager.First.ToArray(), fused.First.ToArray());
        double second = Worst(eager.Second.ToArray(), fused.Second.ToArray());
        Assert.True(first <= Tolerance, $"{name}: fused first network diverged from eager by {first:G6}.");
        Assert.True(second <= Tolerance, $"{name}: fused second network diverged from eager by {second:G6}.");
    }

    [Fact(Timeout = 120000)]
    public async Task AcganSteps_RunFused_AndReadEachStepsSamplesAndClasses()
    {
        await Task.Yield();
        ACGAN<double> Make()
        {
            var gan = new ACGAN<double>(
                DenseNet(NeuralNetworkTaskType.Generative, 16, 16, 4, new TanhActivation<double>()),
                DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 4, new IdentityActivation<double>()),
                numClasses: 3,
                inputType: InputType.OneDimensional);
            gan.Generator.Predict(Data(16, 0));
            gan.Discriminator.Predict(Data(4, 0));
            return gan;
        }
        var acgan = Make();
        var twin = Make();
        twin.Generator.SetParameters(acgan.Generator.GetParameters());
        twin.Discriminator.SetParameters(acgan.Discriminator.GetParameters());
        var before = acgan.Generator.GetParameters();

        Action<int> Steps(ACGAN<double> gan) => s =>
            gan.TrainStep(Data(4, 100 + s), OneHot(3, s), Data(13, s), OneHot(3, s + 1));
        var eager = RunSteps(acgan.Generator, acgan.Discriminator, Steps(acgan), compile: false);
        var fused = RunSteps(twin.Generator, twin.Discriminator, Steps(twin), compile: true);
        AssertFusedMatchesEager("ACGAN", 2, eager, fused, before);
    }

    [Fact(Timeout = 120000)]
    public async Task InfoGanSteps_RunFused_AndTrainGeneratorQAndDiscriminatorAtOneIterate()
    {
        // The generator and Q share one loss and step from the same iteration's weights; the discriminator trains
        // on each iteration's own samples.
        await Task.Yield();
        InfoGAN<double> Make()
        {
            var gan = new InfoGAN<double>(
                DenseNet(NeuralNetworkTaskType.Regression, 6, 16, 4, new TanhActivation<double>()),
                DenseNet(NeuralNetworkTaskType.BinaryClassification, 4, 16, 1, new IdentityActivation<double>()),
                DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 2, new IdentityActivation<double>()),
                latentCodeSize: 2,
                inputType: InputType.OneDimensional);
            gan.Generator.Predict(Data(6, 0));
            gan.Discriminator.Predict(Data(4, 0));
            gan.QNetwork.Predict(Data(4, 0));
            return gan;
        }
        var infogan = Make();
        var twin = Make();
        twin.Generator.SetParameters(infogan.Generator.GetParameters());
        twin.Discriminator.SetParameters(infogan.Discriminator.GetParameters());
        twin.QNetwork.SetParameters(infogan.QNetwork.GetParameters());
        var before = infogan.Generator.GetParameters();

        Action<int> Steps(InfoGAN<double> gan) => s => gan.TrainStep(Data(4, 100 + s), Data(4, s), Data(2, 50 + s));
        int discriminatorFused = twin.Discriminator.CustomFusedStepCount;
        var eager = RunSteps(infogan.Generator, infogan.QNetwork, Steps(infogan), compile: false);
        var fused = RunSteps(twin.Generator, twin.QNetwork, Steps(twin), compile: true);
        AssertFusedMatchesEager("InfoGAN", 2, eager, fused, before);

        Assert.Equal(4, twin.Discriminator.CustomFusedStepCount - discriminatorFused);
        double discriminator = Worst(infogan.Discriminator.GetParameters().ToArray(), twin.Discriminator.GetParameters().ToArray());
        Assert.True(discriminator <= Tolerance, $"InfoGAN: fused discriminator diverged from eager by {discriminator:G6}.");
    }

    [Fact(Timeout = 120000)]
    public async Task Pix2PixSteps_RunFused_AndReadEachStepsImagePairs()
    {
        // The discriminator scores each step's source paired with its target and with the generated image; the
        // generator's L1 term reads the step's own target.
        await Task.Yield();
        Pix2Pix<double> Make()
        {
            var gan = new Pix2Pix<double>(
                DenseNet(NeuralNetworkTaskType.Generative, 16, 16, 4, new TanhActivation<double>()),
                DenseNet(NeuralNetworkTaskType.Regression, 20, 16, 1, new IdentityActivation<double>()),
                InputType.OneDimensional);
            gan.Generator.Predict(Data(16, 0));
            gan.Discriminator.Predict(Data(20, 0));
            return gan;
        }
        var pix2pix = Make();
        var twin = Make();
        twin.Generator.SetParameters(pix2pix.Generator.GetParameters());
        twin.Discriminator.SetParameters(pix2pix.Discriminator.GetParameters());
        var before = pix2pix.Generator.GetParameters();

        Action<int> Steps(Pix2Pix<double> gan) => s => gan.TrainStep(Data(16, s), Data(4, 100 + s));
        var eager = RunSteps(pix2pix.Generator, pix2pix.Discriminator, Steps(pix2pix), compile: false);
        var fused = RunSteps(twin.Generator, twin.Discriminator, Steps(twin), compile: true);
        AssertFusedMatchesEager("Pix2Pix", 2, eager, fused, before);
    }

    // A copy shares its weights' storage with its source until one of them writes. The generators' plan reads both
    // discriminators, which step after it.
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CycleGanSteps_RunFused_WithBothGeneratorsOnOnePlan(bool cloned)
    {
        // As with the reference's two optimizers, both generators train on one plan per iteration and both discriminators
        // on another; all four must land where the eager iterations put them.
        await Task.Yield();
        CycleGAN<double> Make()
        {
            var gan = new CycleGAN<double>(
                DenseNet(NeuralNetworkTaskType.Generative, 4, 16, 4, new TanhActivation<double>()),
                DenseNet(NeuralNetworkTaskType.Generative, 4, 16, 4, new TanhActivation<double>()),
                DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 1, new IdentityActivation<double>()),
                DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 1, new IdentityActivation<double>()),
                InputType.OneDimensional);
            foreach (var network in new[] { gan.GeneratorAtoB, gan.GeneratorBtoA, gan.DiscriminatorA, gan.DiscriminatorB })
                network.Predict(Data(4, 0));
            return gan;
        }
        var cyclegan = Make();
        var twin = Make();
        twin.GeneratorAtoB.SetParameters(cyclegan.GeneratorAtoB.GetParameters());
        twin.GeneratorBtoA.SetParameters(cyclegan.GeneratorBtoA.GetParameters());
        twin.DiscriminatorA.SetParameters(cyclegan.DiscriminatorA.GetParameters());
        twin.DiscriminatorB.SetParameters(cyclegan.DiscriminatorB.GetParameters());
        var source = twin;
        var sourceWeights = source.DiscriminatorB.GetParameters();
        if (cloned)
        {
            twin = Assert.IsType<CycleGAN<double>>(source.Clone());
            foreach (var network in new[] { twin.DiscriminatorA, twin.DiscriminatorB })
                Assert.Contains(network.CollectModelTrainableTensors(), weight => weight.HasPendingCopyOnWritePeer);
        }

        var before = cyclegan.GeneratorAtoB.GetParameters();

        Action<int> Steps(CycleGAN<double> gan) => s => gan.TrainStep(Data(4, s), Data(4, 100 + s));
        int discriminatorsFused = twin.DiscriminatorA.CustomFusedStepCount + twin.DiscriminatorB.CustomFusedStepCount;
        var eager = RunSteps(cyclegan.GeneratorAtoB, cyclegan.GeneratorBtoA, Steps(cyclegan), compile: false);
        var fused = RunSteps(twin.GeneratorAtoB, twin.GeneratorBtoA, Steps(twin), compile: true);
        AssertFusedMatchesEager("CycleGAN", 1, eager, fused, before);

        Assert.Equal(4, twin.DiscriminatorA.CustomFusedStepCount + twin.DiscriminatorB.CustomFusedStepCount - discriminatorsFused);
        foreach (var (eagerNet, fusedNet, name) in new[]
        {
            (cyclegan.DiscriminatorA, twin.DiscriminatorA, "discriminator A"),
            (cyclegan.DiscriminatorB, twin.DiscriminatorB, "discriminator B"),
        })
        {
            double worst = Worst(eagerNet.GetParameters().ToArray(), fusedNet.GetParameters().ToArray());
            Assert.True(worst <= Tolerance, $"CycleGAN {name}: fused diverged from eager by {worst:G6}.");
        }

        if (cloned) Assert.Equal(sourceWeights.ToArray(), source.DiscriminatorB.GetParameters().ToArray());
    }

    // One model, the networks whose compiled steps carry its optimizers, its training step and its settings by name.
    private sealed class Subject
    {
        public Subject(NeuralNetworkBase<double>[] networks, Action<int> step, Action<string, double> set)
        {
            Networks = networks;
            Step = step;
            Set = set;
        }

        public NeuralNetworkBase<double>[] Networks { get; }

        public Action<int> Step { get; }

        public Action<string, double> Set { get; }
    }

    private static T Matching<T>(T gan) where T : GenerativeAdversarialNetwork<double>
    {
        gan.EnableFeatureMatching();
        gan.FeatureMatchingLayers = [0];
        gan.FeatureMatchingWeight = 5.0;
        return gan;
    }

    private static void SetShared(GenerativeAdversarialNetwork<double> gan, string setting, double value)
    {
        switch (setting)
        {
            case "matching weight": gan.FeatureMatchingWeight = value; break;
            case "shared weight": gan.AuxiliaryLossWeight = value; break;
            case "layers": gan.FeatureMatchingLayers = [(int)value]; break;
            case "matching off": gan.EnableFeatureMatching(false); break;
            default: throw new ArgumentException($"Unknown setting {setting}.", nameof(setting));
        }
    }

    private static Subject Make(string model)
    {
        switch (model)
        {
            case "GAN":
            {
                var gan = Matching(Build());
                return new Subject([Net(gan.Generator), Net(gan.Discriminator)],
                    s => gan.Train(Data(8, s), Data(4, 100 + s)), (name, value) => SetShared(gan, name, value));
            }

            case "ConditionalGAN":
            {
                var gan = Matching(BuildConditional());
                gan.Generator.Predict(Data(9, 0));
                gan.Discriminator.Predict(Data(7, 0));
                return new Subject([gan.Generator, gan.Discriminator],
                    s => gan.TrainStep(Data(4, 100 + s), OneHot(3, s), Data(6, s)), (name, value) => SetShared(gan, name, value));
            }

            case "BigGAN":
            {
                var options = new BigGANOptions
                {
                    LatentSize = 6, NumClasses = 3, ClassEmbeddingDim = 4, ImageChannels = 1, ImageHeight = 16, ImageWidth = 16,
                    GeneratorChannels = 2, DiscriminatorChannels = 2, AttentionResolutions = [8], CriticIterations = 1, AverageDecay = 0,
                    InitialLearningRate = 1e-3, DiscriminatorLearningRate = 1e-3, Seed = 5,
                };
                var gan = Matching(new BigGAN<double>(options));
                return new Subject([gan.Generator, gan.Discriminator],
                    s => gan.Train(Images(s, 4, 9), Images(100 + s, 4, 1, 16, 16)),
                    (name, value) =>
                    {
                        switch (name)
                        {
                            case "generator penalty": options.GeneratorOrthogonalPenalty = value; break;
                            case "discriminator penalty": options.DiscriminatorOrthogonalPenalty = value; break;
                            case "split": options.SplitDiscriminatorBatch = !options.SplitDiscriminatorBatch; break;
                            default: SetShared(gan, name, value); break;
                        }
                    });
            }

            case "ProgressiveGAN":
            {
                var options = new ProgressiveGANOptions
                {
                    LatentSize = 6, ImageChannels = 1, MaxResolutionLevel = 2, StartResolutionLevel = 1, AutomaticGrowth = false,
                    ResetOptimizersOnGrowth = false,
                    GeneratorChannels = 4, DiscriminatorChannels = 4, ChannelBudget = 16, GradientPenaltyWeight = 0, AverageDecay = 0, Seed = 5,
                };
                var gan = Matching(new ProgressiveGAN<double>(options));
                // The default selection depends on the size the networks have grown to.
                gan.FeatureMatchingLayers = null;
                gan.EnableGradientPenalty(false);
                return new Subject([gan.Generator, gan.Discriminator],
                    s => gan.Train(Images(s, 4, 6), Images(100 + s, 4, 1, 16, 16)),
                    (name, value) =>
                    {
                        if (name == "drift") options.DriftPenalty = value;
                        else if (name == "size") gan.Grow();
                        else SetShared(gan, name, value);
                    });
            }

            case "Pix2Pix":
            {
                var options = new Pix2PixOptions { InitialLearningRate = 1e-3, L1Lambda = 1.0 };
                var gan = new Pix2Pix<double>(
                    DenseNet(NeuralNetworkTaskType.Generative, 16, 16, 4, new TanhActivation<double>()),
                    DenseNet(NeuralNetworkTaskType.Regression, 20, 16, 1, new IdentityActivation<double>()),
                    InputType.OneDimensional, options: options);
                gan.Generator.Predict(Data(16, 0));
                gan.Discriminator.Predict(Data(20, 0));
                return new Subject([gan.Generator, gan.Discriminator],
                    s => gan.TrainStep(Data(16, s), Data(4, 100 + s)),
                    (name, value) =>
                    {
                        if (name == "L1") options.L1Lambda = value;
                        else options.AdversarialLoss = AdversarialLossType.Wasserstein;
                    });
            }

            case "CycleGAN":
            {
                // The pool of earlier images draws once it is full; both runs must draw the same.
                var options = new CycleGANOptions { InitialLearningRate = 1e-3, CycleWeightA = 1.0, CycleWeightB = 1.0, Seed = 42 };
                var gan = new CycleGAN<double>(
                    DenseNet(NeuralNetworkTaskType.Generative, 4, 16, 4, new TanhActivation<double>()),
                    DenseNet(NeuralNetworkTaskType.Generative, 4, 16, 4, new TanhActivation<double>()),
                    DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 1, new IdentityActivation<double>()),
                    DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 1, new IdentityActivation<double>()),
                    InputType.OneDimensional, options: options);
                NeuralNetworkBase<double>[] networks = [gan.GeneratorAtoB, gan.GeneratorBtoA, gan.DiscriminatorA, gan.DiscriminatorB];
                foreach (var network in networks) network.Predict(Data(4, 0));
                return new Subject(networks, s => gan.TrainStep(Data(4, s), Data(4, 100 + s)),
                    (name, value) =>
                    {
                        switch (name)
                        {
                            case "cycle A": options.CycleWeightA = value; break;
                            case "cycle B": options.CycleWeightB = value; break;
                            case "identity": options.IdentityWeight = value; break;
                            default: options.AdversarialLoss = AdversarialLossType.Wasserstein; break;
                        }
                    });
            }

            case "InfoGAN":
            {
                var options = new InfoGANOptions { NumCategoricalCodes = 0, NumContinuousCodes = 2 };
                var gan = new InfoGAN<double>(
                    DenseNet(NeuralNetworkTaskType.Regression, 6, 16, 4, new TanhActivation<double>()),
                    DenseNet(NeuralNetworkTaskType.BinaryClassification, 4, 16, 1, new IdentityActivation<double>()),
                    DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 2, new IdentityActivation<double>()),
                    latentCodeSize: 2, inputType: InputType.OneDimensional, options: options);
                gan.Generator.Predict(Data(6, 0));
                gan.Discriminator.Predict(Data(4, 0));
                gan.QNetwork.Predict(Data(4, 0));
                return new Subject([gan.Generator, gan.Discriminator, gan.QNetwork],
                    s => gan.TrainStep(Data(4, 100 + s), Data(4, s), Data(2, 50 + s)),
                    (name, value) =>
                    {
                        if (name == "mutual information") options.MutualInfoCoefficient = value;
                        else options.NumContinuousCodes = (int)value;
                    });
            }

            default: throw new ArgumentException($"Unknown model {model}.", nameof(model));
        }
    }

    // Trains from the given weights and changes settings between the steps. Compiled, every step must run on a plan, and
    // the plan that ends up holding each optimizer must have counted all of its steps. Plans gets every plan that did.
    private static double[] TrainWithChanges(string model, List<Vector<double>> start, Action<Subject, int>? beforeStep, int steps,
        bool compile, List<object>? plans = null)
    {
        var subject = Make(model);
        foreach (var network in subject.Networks) network.MaterializeParameters();
        if (start.Count == 0) start.AddRange(subject.Networks.Select(network => network.GetParameters()));
        for (int n = 0; n < start.Count; n++) subject.Networks[n].SetParameters(start[n]);

        int optimizers = model == "InfoGAN" ? 3 : 2;
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            int fusedBefore = subject.Networks.Sum(network => network.CustomFusedStepCount);
            int eagerBefore = subject.Networks.Sum(network => network.CustomEagerStepCount);
            for (int s = 1; s <= steps; s++)
            {
                beforeStep?.Invoke(subject, s);
                subject.Step(s);
                if (plans is null) continue;
                foreach (var plan in subject.Networks.SelectMany(network => CompiledTapeTrainingStep<double>.ConfiguredPlansOf(network)))
                    if (!plans.Any(known => ReferenceEquals(known, plan))) plans.Add(plan);
            }

            int fused = subject.Networks.Sum(network => network.CustomFusedStepCount) - fusedBefore;
            int eager = subject.Networks.Sum(network => network.CustomEagerStepCount) - eagerBefore;
            Assert.Equal(compile ? optimizers * steps : 0, fused);
            Assert.Equal(compile ? 0 : optimizers * steps, eager);
            if (compile)
            {
                var configured = subject.Networks.SelectMany(network => CompiledTapeTrainingStep<double>.ConfiguredPlansOf(network))
                    .Select(plan => Assert.IsAssignableFrom<ICompiledTrainingPlanIntrospection<double>>(plan)).ToList();
                Assert.Equal(optimizers, configured.Count);
                Assert.All(configured, plan => Assert.Equal(steps, plan.OptimizerStep));
            }

            return subject.Networks.SelectMany(network => network.GetParameters().ToArray()).ToArray();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
        }
    }

    // A setting changed after compiled steps must act as in an uncompiled run, with the optimizer's moments kept: Adam
    // restarted at the change would move the weights by whole learning rates.
    [Theory(Timeout = 300000)]
    [InlineData("GAN", "matching weight", 50.0)]
    [InlineData("GAN", "shared weight", 50.0)]
    [InlineData("GAN", "layers", -1.0)]
    [InlineData("GAN", "matching off", 0.0)]
    [InlineData("ConditionalGAN", "matching weight", 50.0)]
    [InlineData("ConditionalGAN", "shared weight", 50.0)]
    [InlineData("ConditionalGAN", "layers", -1.0)]
    [InlineData("ConditionalGAN", "matching off", 0.0)]
    [InlineData("BigGAN", "generator penalty", 10.0)]
    [InlineData("BigGAN", "discriminator penalty", 10.0)]
    [InlineData("BigGAN", "matching weight", 50.0)]
    // Splitting the batch only advances the spectral normalization once more per step.
    [InlineData("BigGAN", "split", 0.0, false)]
    [InlineData("ProgressiveGAN", "drift", 10.0)]
    [InlineData("ProgressiveGAN", "size", 0.0)]
    [InlineData("ProgressiveGAN", "matching weight", 50.0)]
    [InlineData("Pix2Pix", "L1", 100.0)]
    [InlineData("Pix2Pix", "adversarial", 0.0)]
    [InlineData("CycleGAN", "cycle A", 100.0)]
    [InlineData("CycleGAN", "cycle B", 100.0)]
    [InlineData("CycleGAN", "identity", 0.0)]
    [InlineData("CycleGAN", "adversarial", 0.0)]
    [InlineData("InfoGAN", "mutual information", 50.0)]
    [InlineData("InfoGAN", "continuous codes", 1.0)]
    public async Task ChangedSetting_ReachesTheCompiledSteps(string model, string setting, double value, bool movesTheWeights = true)
    {
        await Task.Yield();
        var start = new List<Vector<double>>();
        void Change(Subject subject, int step)
        {
            if (step == 3) subject.Set(setting, value);
        }

        var eager = TrainWithChanges(model, start, Change, 4, compile: false);
        var compiled = TrainWithChanges(model, start, Change, 4, compile: true);
        double worst = Worst(eager, compiled);
        Assert.True(worst <= Tolerance, $"{model}, {setting}: the compiled run diverged from the uncompiled one by {worst:G6}.");
        if (!movesTheWeights) return;
        double effect = Worst(eager, TrainWithChanges(model, start, null, 4, compile: false));
        Assert.True(effect > 3 * Tolerance, $"{model}, {setting}: the change barely moved the weights ({effect:G6}), so this proves nothing.");
    }

    // A weight that a schedule changes at every step is an input of the plan: 50 values, one plan per optimizer.
    [Theory(Timeout = 600000)]
    [InlineData("GAN", "matching weight")]
    [InlineData("GAN", "shared weight")]
    [InlineData("ConditionalGAN", "matching weight")]
    [InlineData("BigGAN", "generator penalty")]
    [InlineData("BigGAN", "discriminator penalty")]
    [InlineData("BigGAN", "matching weight")]
    [InlineData("ProgressiveGAN", "drift")]
    [InlineData("ProgressiveGAN", "matching weight")]
    [InlineData("Pix2Pix", "L1")]
    [InlineData("CycleGAN", "cycle A")]
    [InlineData("CycleGAN", "cycle B")]
    [InlineData("CycleGAN", "identity")]
    [InlineData("InfoGAN", "mutual information")]
    public async Task WeightChangedAtEveryStep_KeepsOnePlanPerOptimizer(string model, string setting)
    {
        await Task.Yield();
        var start = new List<Vector<double>>();
        void WarmUp(Subject subject, int step) => subject.Set(setting, 0.02 * step);

        var eager = TrainWithChanges(model, start, WarmUp, 50, compile: false);
        var plans = new List<object>();
        var compiled = TrainWithChanges(model, start, WarmUp, 50, compile: true, plans);
        Assert.Equal(model == "InfoGAN" ? 3 : 2, plans.Count);
        double worst = Worst(eager, compiled);
        Assert.True(worst <= Tolerance, $"{model}, {setting}: 50 compiled steps diverged from the uncompiled ones by {worst:G6}.");
    }

    private static Tensor<double> Images(int step, params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = Math.Sin(0.37 * i + 1.3 * step);
        return tensor;
    }

    private static StyleGAN<double> MakeStyleGan(bool mixing, double r1Gamma)
    {
        // The synthesis network injects per-pixel noise (Karras et al. 2019, Sec. 3.2) drawn from the model's random
        // stream. A fixed fallback seed gives twins the same stream, so an eager model and its fused twin see the same
        // noise at every step.
        var previousFallback = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed;
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed = 2019;
        try
        {
            return BuildStyleGan(mixing, r1Gamma);
        }
        finally
        {
            AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed = previousFallback;
        }
    }

    private static StyleGAN<double> BuildStyleGan(bool mixing, double r1Gamma)
    {
        var gan = new StyleGAN<double>(
            DenseNet(NeuralNetworkTaskType.Regression, 16, 16, 8, new IdentityActivation<double>()),
            // StyleGAN builds its own style-modulated synthesis network (Karras et al. 2019); its architecture
            // only sets the output size.
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Generative, inputSize: 8, outputSize: 4),
            DenseNet(NeuralNetworkTaskType.Regression, 4, 16, 1, new IdentityActivation<double>()),
            latentSize: 16,
            intermediateLatentSize: 8,
            inputType: InputType.OneDimensional,
            options: new AiDotNet.NeuralNetworks.Options.StyleGANOptions
            {
                EnableStyleMixing = mixing, StyleMixingProbability = 1.0, R1Gamma = r1Gamma,
            });
        gan.Generate(Data(16, 0)); // materializes the mapping and synthesis networks
        gan.Discriminator.Predict(Data(4, 0));
        return gan;
    }

    [Fact(Timeout = 120000)]
    public async Task StyleGanSteps_RunFused_AndTakeTheEagerIteration()
    {
        // Mapping and synthesis train on one loss at their own rates, both at this iteration's weights; the
        // discriminator without R1 (see StyleGanR1Steps_KeepTheDiscriminatorEager). Style mixing draws from unseeded
        // generators, so this comparison runs without it.
        await Task.Yield();
        var stylegan = MakeStyleGan(mixing: false, r1Gamma: 0.0);
        var twin = MakeStyleGan(mixing: false, r1Gamma: 0.0);
        twin.MappingNetwork.SetParameters(stylegan.MappingNetwork.GetParameters());
        twin.SynthesisNetwork.SetParameters(stylegan.SynthesisNetwork.GetParameters());
        twin.Discriminator.SetParameters(stylegan.Discriminator.GetParameters());
        var before = stylegan.SynthesisNetwork.GetParameters();

        Action<int> Steps(StyleGAN<double> gan) => s => gan.TrainStep(Data(4, 100 + s), Data(16, s));
        int discriminatorFused = twin.Discriminator.CustomFusedStepCount;
        var eager = RunSteps(stylegan.SynthesisNetwork, stylegan.MappingNetwork, Steps(stylegan), compile: false);
        var fused = RunSteps(twin.SynthesisNetwork, twin.MappingNetwork, Steps(twin), compile: true);
        AssertFusedMatchesEager("StyleGAN", 2, eager, fused, before);

        Assert.Equal(4, twin.Discriminator.CustomFusedStepCount - discriminatorFused);
        double discriminator = Worst(stylegan.Discriminator.GetParameters().ToArray(), twin.Discriminator.GetParameters().ToArray());
        Assert.True(discriminator <= Tolerance, $"StyleGAN discriminator: fused diverged from eager by {discriminator:G6}.");
    }

    [Fact(Timeout = 120000)]
    public async Task StyleGanStepsWithMixing_RunFused()
    {
        // Every step mixes styles, so the mixing latents and mask travel in the mapping step's data each step.
        await Task.Yield();
        var stylegan = MakeStyleGan(mixing: true, r1Gamma: 0.0);
        var networks = new[] { stylegan.MappingNetwork, stylegan.SynthesisNetwork, stylegan.Discriminator };
        var fused0 = networks.Select(n => n.CustomFusedStepCount).ToArray();
        var eager0 = networks.Select(n => n.CustomEagerStepCount).ToArray();
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<double>.Invalidate();
            for (int s = 1; s <= 3; s++) stylegan.TrainStep(Data(4, 100 + s), Data(16, s));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
        for (int i = 0; i < networks.Length; i++)
        {
            Assert.Equal(3, networks[i].CustomFusedStepCount - fused0[i]);
            Assert.Equal(0, networks[i].CustomEagerStepCount - eager0[i]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task StyleGanR1Steps_KeepTheDiscriminatorEager()
    {
        // R1 differentiates the discriminator's input on an inner tape with createGraph. A compiled training trace
        // records no tape, so that step declines the plan and runs on the eager tape (sticky after the first try);
        // the generator's steps, which have no inner tape, stay fused.
        await Task.Yield();
        var stylegan = MakeStyleGan(mixing: false, r1Gamma: 10.0);
        var networks = new[] { stylegan.MappingNetwork, stylegan.SynthesisNetwork, stylegan.Discriminator };
        var fused0 = networks.Select(n => n.CustomFusedStepCount).ToArray();
        var eager0 = networks.Select(n => n.CustomEagerStepCount).ToArray();
        var discriminatorBefore = stylegan.Discriminator.GetParameters();
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<double>.Invalidate();
            for (int s = 1; s <= 3; s++) stylegan.TrainStep(Data(4, 100 + s), Data(16, s));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
        Assert.Equal(3, stylegan.MappingNetwork.CustomFusedStepCount - fused0[0]);
        Assert.Equal(3, stylegan.SynthesisNetwork.CustomFusedStepCount - fused0[1]);
        Assert.Equal(3, stylegan.Discriminator.CustomEagerStepCount - eager0[2]);
        Assert.True(Worst(stylegan.Discriminator.GetParameters().ToArray(), discriminatorBefore.ToArray()) > 0,
            "the eager R1 discriminator steps did not move the discriminator.");
    }}
