using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A paper recipe's schedule spans the run it trains. It used to be laid out over the default 100 iterations, counted in
/// batches, so every longer run spent the rest of its training at the final rate, often zero.
/// </summary>
public class RecipeScheduleRunLengthTests
{
    private const int Run = 324;
    private static readonly int[] Steps = { 0, 1, 20, 40, 100, 162, 200, 243, 323 };

    /// <summary>
    /// The rate of each step against PyTorch's CosineAnnealingLR, OneCycleLR, PolynomialLR and MultiStepLR, and a LinearLR
    /// warmup followed by LinearLR or CosineAnnealingLR in a SequentialLR, for a run of 324 steps.
    /// </summary>
    [Theory]
    [InlineData("Cosine", new[] { 0.001, 0.000999976730796077, 0.0009907213787605557, 0.0009632333647881005, 0.0007849754033658364, 0.0005049999999999999, 0.0003267120262216681, 0.00015498214331265893, 1.002326920392305e-05 })]
    [InlineData("OneCycle", new[] { 3.9999999999999996e-05, 4.025593061822647e-05, 0.0001387931442404398, 0.00039450555467462445, 0.0009993075015042184, 0.0008063010473955111, 0.0005662946879640271, 0.00027684200588314414, 4e-09 })]
    [InlineData("WarmLinear", new[] { 2.5e-05, 4.937500000000001e-05, 0.0005124999999999999, 0.001, 0.000790845070422535, 0.000574718309859155, 0.0004422535211267609, 0.0002923591549295775, 1.3485915492957771e-05 })]
    [InlineData("WarmCosine", new[] { 2.5e-05, 4.937500000000001e-05, 0.0005124999999999999, 0.001, 0.0008949154467922701, 0.000613622064153523, 0.00040708804911216887, 0.00019576135571050795, 1.0030285436673604e-05 })]
    [InlineData("Polynomial", new[] { 0.001, 0.0009972217930669046, 0.0009442689649248774, 0.000888169789506478, 0.000717352650537235, 0.000535886731268146, 0.000421297621696003, 0.00028717458874925856, 5.501859438166695e-06 })]
    [InlineData("MultiStep", new[] { 0.001, 0.001, 0.001, 0.001, 0.001, 0.0001, 0.0001, 1e-05, 1e-05 })]
    public void KnownLength_GivesTheRatesOfPyTorch(string kind, double[] expected)
    {
        var whole = Optimizer(kind);
        whole.BeginTrainingRun(Run, epochs: 12);
        AssertRates(whole, expected, from: 0);

        // Resumed at step 100: the state is loaded into a new optimizer, which is told the steps that are left.
        var first = Optimizer(kind);
        first.BeginTrainingRun(Run, epochs: 12);
        for (int step = 0; step < 100; step++) first.OnBatchEnd();
        var resumed = Optimizer(kind);
        resumed.Deserialize(first.Serialize());
        resumed.BeginTrainingRun(Run - 100, epochs: 9);
        AssertRates(resumed, expected, from: 100);
    }

    /// <summary>Without a known length the rate warms up and then holds: a guessed length would end the decay there.</summary>
    [Theory]
    [InlineData("Cosine")]
    [InlineData("OneCycle")]
    [InlineData("WarmLinear")]
    [InlineData("WarmCosine")]
    [InlineData("Polynomial")]
    [InlineData("MultiStep")]
    public void UnknownLength_HoldsThePeakRate(string kind)
    {
        var optimizer = Optimizer(kind);
        for (int step = 0; step < 40; step++) optimizer.OnBatchEnd();
        for (int step = 40; step < 1000; step++)
        {
            Assert.Equal(1e-3, optimizer.GetCurrentLearningRate(), 12);
            optimizer.OnBatchEnd();
        }
    }

    /// <summary>Training again goes on from the step reached, on the longer schedule, without a second warmup.</summary>
    [Fact]
    public void ASecondRun_ContinuesTheSchedule()
    {
        var optimizer = Optimizer("WarmCosine");
        optimizer.BeginTrainingRun(200, epochs: 2);
        for (int step = 0; step < 200; step++) optimizer.OnBatchEnd();
        Assert.Equal(1e-5, optimizer.GetCurrentLearningRate(), 12);

        optimizer.BeginTrainingRun(200, epochs: 2);
        double expected = 1e-5 + 0.5 * (1e-3 - 1e-5) * (1.0 + Math.Cos(Math.PI * 160 / 360));
        Assert.Equal(expected, optimizer.GetCurrentLearningRate(), 12);
        for (int step = 0; step < 200; step++) optimizer.OnBatchEnd();
        Assert.Equal(1e-5, optimizer.GetCurrentLearningRate(), 12);
    }

    /// <summary>A caller's schedule on a recipe's optimizer keeps its own length, also when it has the recipe's type.</summary>
    [Fact]
    public void ACallersSchedule_IsNotFitted()
    {
        var optimizer = Optimizer("WarmCosine");
        optimizer.BeginTrainingRun(200, epochs: 2);
        Assert.IsType<LinearWarmupScheduler>(optimizer.LearningRateScheduler);

        var own = new LinearWarmupScheduler(1e-3, 4, 10);
        CallersSchedule.Mark(own);
        optimizer.SetLearningRateScheduler(own);
        optimizer.BeginTrainingRun(200, epochs: 2);
        Assert.Same(own, optimizer.LearningRateScheduler);
    }

    /// <summary>
    /// A run shorter than a Noam schedule's 4000 warmup steps, or of unknown length, shortens the warmup and keeps the
    /// paper's peak rate. The formula alone would raise it by the square root of the shortening.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(324)]
    [InlineData(8000)]
    public void Noam_KeepsThePeakRateOfThePaper(int run)
    {
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(new NoamProbe(), modelDimensionOverride: 512));
        optimizer.BeginTrainingRun(run, epochs: 1);

        double peak = 0.0;
        for (int step = 0; step < Math.Max(run, 100); step++)
        {
            peak = Math.Max(peak, optimizer.GetCurrentLearningRate());
            optimizer.OnBatchEnd();
        }

        Assert.Equal(1.0 / Math.Sqrt(512.0 * 4000.0), peak, 12);
    }

    /// <summary>
    /// A recipe that states a peak rate instead of a model dimension follows the same curve scaled to that peak: linear
    /// warmup, then inverse square root decay. Without a known length the rate warms up and holds the peak.
    /// </summary>
    [Theory]
    [InlineData(0, 10)]
    [InlineData(324, 32)]
    [InlineData(8000, 4000)]
    public void Noam_WithAStatedPeakRate_NeedsNoDimension(int run, int warmup)
    {
        const double peak = 1e-4;
        var model = new NoamPeakProbe();
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model));
        Assert.NotNull(optimizer.LearningRateScheduler);
        Assert.Empty(Assert.Single(PaperOptimizerFactory.ReportsFor(model)).Unhonoured);
        optimizer.BeginTrainingRun(run, epochs: 1);

        for (int step = 0; step < Math.Max(run, 100); step++)
        {
            double t = step + 1.0;
            double rate = optimizer.GetCurrentLearningRate();
            if (run > 0) Assert.Equal(peak * Math.Min(t / warmup, Math.Sqrt(warmup / t)), rate, 15);
            else if (step >= warmup) Assert.Equal(peak, rate, 15);
            else Assert.InRange(rate, peak / warmup * 0.999, peak);
            optimizer.OnBatchEnd();
        }
    }

    /// <summary>With neither a dimension nor a rate the peak is unknown: the report says so and the rate still warms up.</summary>
    [Fact]
    public void Noam_WithoutDimensionOrRate_IsReportedAndWarmsUp()
    {
        var model = new NoamProbe();
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model));

        Assert.Contains(Assert.Single(PaperOptimizerFactory.ReportsFor(model)).Unhonoured, note => note.Contains("Noam"));
        double first = optimizer.GetCurrentLearningRate();
        for (int step = 0; step < 20; step++) optimizer.OnBatchEnd();
        Assert.InRange(first, 1e-12, optimizer.GetCurrentLearningRate() / 2);
    }

    /// <summary>A step count the model's settings state is kept, and so is a schedule that came with a loaded state.</summary>
    [Fact]
    public void AStatedLengthOrALoadedSchedule_IsKept()
    {
        var stated = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(new CosineProbe(), trainingStepsOverride: 50));
        stated.BeginTrainingRun(Run, epochs: 12);
        for (int step = 0; step < 50; step++) stated.OnBatchEnd();
        Assert.Equal(1e-5, stated.GetCurrentLearningRate(), 12);

        var configured = Optimizer("Cosine");
        configured.SetLearningRateScheduler(new ExponentialLRScheduler(0.1, gamma: 0.5));
        var loaded = Optimizer("Cosine");
        loaded.Deserialize(configured.Serialize());
        loaded.BeginTrainingRun(Run, epochs: 12);
        loaded.OnBatchEnd();
        Assert.Equal(0.05, loaded.GetCurrentLearningRate(), 12);
    }

    /// <summary>A run through the builder ends at the schedule's final rate, not a hundred batches after its start.</summary>
    [Fact(Timeout = 120000)]
    public async Task ABuilderRun_EndsAtTheFinalRate()
    {
        var random = new Random(5);
        var x = new Tensor<double>(new[] { 1200, 4 });
        var y = new Tensor<double>(new[] { 1200, 1 });
        for (int row = 0; row < 1200; row++)
        {
            double sum = 0.0;
            for (int column = 0; column < 4; column++)
            {
                x[row, column] = random.NextDouble() - 0.5;
                sum += (column + 1) * x[row, column];
            }

            y[row, 0] = sum;
        }

        var model = new CosineProbe();
        var optimizer = model.Paper;
        optimizer.GetOptions().MaxIterations = 12;
        optimizer.GetOptions().UseEarlyStopping = false;
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        int steps = model.Rates.Count;
        Assert.True(steps > 200, $"The run took {steps} steps; the fault shows from step 100 on.");
        for (int step = 0; step < steps; step++)
            Assert.Equal(1e-5 + 0.5 * (1e-3 - 1e-5) * (1.0 + Math.Cos(Math.PI * step / steps)), model.Rates[step], 12);
        Assert.Equal(1e-5, optimizer.GetCurrentLearningRate(), 12);
    }

    private static void AssertRates(
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer, double[] expected, int from)
    {
        int step = from;
        for (int i = 0; i < Steps.Length; i++)
        {
            if (Steps[i] < from) continue;
            for (; step < Steps[i]; step++) optimizer.OnBatchEnd();
            double rate = optimizer.GetCurrentLearningRate();
            Assert.True(Math.Abs(rate - expected[i]) <= expected[i] * 1e-12, $"Step {step}: {rate:R}, PyTorch {expected[i]:R}");
        }
    }

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Optimizer(string kind)
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.AdamW) { LearningRate = 1e-3, Source = "Synthetic fixture" };
        switch (kind)
        {
            case "Cosine":
                recipe.Schedule = LearningRateSchedulerType.CosineAnnealing;
                recipe.MinLearningRate = 1e-5;
                break;
            case "OneCycle":
                recipe.Schedule = LearningRateSchedulerType.OneCycle;
                break;
            case "WarmLinear":
                recipe.Schedule = LearningRateSchedulerType.LinearWarmup;
                recipe.PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear;
                recipe.WarmupSteps = 40;
                recipe.MinLearningRate = 1e-5;
                break;
            case "WarmCosine":
                recipe.Schedule = LearningRateSchedulerType.CosineAnnealing;
                recipe.WarmupSteps = 40;
                recipe.MinLearningRate = 1e-5;
                break;
            case "Polynomial":
                recipe.Schedule = LearningRateSchedulerType.Polynomial;
                recipe.DecayRate = 0.9;
                break;
            case "MultiStep":
                recipe.Schedule = LearningRateSchedulerType.MultiStep;
                recipe.MilestoneFractions = new[] { 0.5, 0.75 };
                recipe.DecayRate = 0.1;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown schedule.");
        }

        return Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFromRecipe<double, Tensor<double>, Tensor<double>>(new NeuralNetwork<double>(Architecture()), recipe));
    }

    private static NeuralNetworkArchitecture<double> Architecture()
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 1);

    [PaperOptimizer(OptimizerKind.Adam, Schedule = LearningRateSchedulerType.Noam, WarmupSteps = 4000, Source = "Synthetic fixture")]
    private sealed class NoamProbe : NeuralNetwork<double>
    {
        public NoamProbe() : base(Architecture()) { }
    }

    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Schedule = LearningRateSchedulerType.Noam, WarmupSteps = 4000,
                    Source = "Synthetic fixture")]
    private sealed class NoamPeakProbe : NeuralNetwork<double>
    {
        public NoamPeakProbe() : base(Architecture()) { }
    }

    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, MinLearningRate = 1e-5,
                    Schedule = LearningRateSchedulerType.CosineAnnealing, Source = "Synthetic fixture")]
    private sealed class CosineProbe : NeuralNetwork<double>
    {
        public CosineProbe() : base(Architecture())
        {
            Paper = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
                PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(this));
            SetBaseTrainOptimizer(Paper);
        }

        public GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Paper { get; }

        public List<double> Rates { get; } = new();

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            Rates.Add(Paper.GetCurrentLearningRate());
            base.Train(input, expectedOutput);
        }
    }
}
