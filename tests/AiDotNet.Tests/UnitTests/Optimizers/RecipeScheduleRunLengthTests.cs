using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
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

    /// <summary>
    /// Every recipe that declares a warmup gets one before the run's length is known, also a Noam schedule whose model width
    /// is not known: UniAudio lost its warmup that way.
    /// </summary>
    [Fact]
    public void UnknownLength_EveryDeclaredWarmupIsApplied()
    {
        using var network = new NeuralNetwork<double>(Architecture());
        var without = new List<string>();
        int warmups = 0;
        foreach (var type in typeof(PaperOptimizerAttribute).Assembly.GetTypes())
        {
            foreach (PaperOptimizerAttribute recipe in type.GetCustomAttributes(typeof(PaperOptimizerAttribute), inherit: false))
            {
                if (recipe.WarmupSteps <= 1) continue;

                // A recipe that names no optimizer only documents the model; nothing is built from it.
                if (recipe.Optimizer == OptimizerKind.Unspecified) continue;

                // Chameleon states no decay rate and builds its optimizer itself, so the factory never gets its recipe.
                if (recipe.Schedule == LearningRateSchedulerType.Exponential && double.IsNaN(recipe.DecayRate)) continue;
                if (PaperOptimizerFactory.CreateFromRecipe<double, Tensor<double>, Tensor<double>>(network, recipe)
                    is not GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer) continue;
                warmups++;
                var schedule = optimizer.LearningRateScheduler;
                double first = schedule?.CurrentLearningRate ?? double.NaN;
                for (int step = 0; step < 5; step++) schedule?.Step();
                if (!(schedule?.CurrentLearningRate > first)) without.Add($"{type.Name} ({recipe.Schedule}, {recipe.ScheduleStepMode})");
            }
        }

        Assert.True(warmups > 50, $"Only {warmups} recipes with a warmup were found.");
        Assert.True(without.Count == 0, $"{without.Count} of {warmups} have no warmup: {string.Join("; ", without)}");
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

    /// <summary>The schedule spans the updates a streamed run really makes, whichever way its batches become updates.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("batches", 30)]          // 10 batches of 4 an epoch, 3 epochs
    [InlineData("last batch smaller", 33)] // 42 rows
    [InlineData("accumulation", 12)]     // 3 batches an update, the last of an epoch with one
    [InlineData("step budget", 17)]
    [InlineData("distillation", 60)]     // each batch of 4 is distilled 2 rows at a time
    [InlineData("distillation, last batch smaller", 63)]
    [InlineData("distillation, step budget", 25)]
    public async Task AStreamedRun_SpansTheUpdatesItMakes(string kind, int updates)
    {
        var model = new CosineProbe();
        model.Paper.GetOptions().MaxIterations = 3;
        model.Paper.GetOptions().UseEarlyStopping = false;
        var builder = Builder(model, Loader(kind.EndsWith("smaller", StringComparison.Ordinal) ? 42 : 40), new()
        {
            Seed = 3,
            GradientAccumulationSteps = kind == "accumulation" ? 3 : 1,
            MaxSteps = kind.EndsWith("step budget", StringComparison.Ordinal) ? updates : null,
        });
        if (kind.StartsWith("distillation", StringComparison.Ordinal))
        {
            builder.ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>>
            {
                TeacherForward = input => new Tensor<double>(new[] { input.Shape[0], 1 }),
                BatchSize = 2,
                ValidateAfterEpoch = false,
                UseEarlyStopping = false,
            });
        }

        await builder.BuildAsync();
        Assert.Equal(updates, model.Updates);
        Assert.Equal(model.Updates, Horizon(model.Paper));
        Assert.Equal(1e-5, model.Paper.GetCurrentLearningRate(), 12);
    }

    /// <summary>
    /// A batch whose samples differ in shape takes an update per sample. How many follow is not known, so the rate holds its
    /// peak, where a horizon counted in batches ended the decay halfway.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ABatchTrainedPerSample_HoldsThePeakRate()
    {
        var model = new CosineProbe();
        model.Paper.GetOptions().MaxIterations = 3;
        model.Paper.GetOptions().UseEarlyStopping = false;
        await Builder(model, Loader(40, differentShapes: true), new() { Seed = 3 }).BuildAsync();

        Assert.True(model.Updates > 30, $"{model.Updates} updates");
        Assert.Equal(model.Updates, model.Rates.Count);
        Assert.All(model.Rates, rate => Assert.Equal(1e-3, rate, 12));
    }

    /// <summary>
    /// The first batches of different shapes come after 80% of the counted updates. The rate stays where the cosine had
    /// brought it: back at the peak it could undo a nearly finished training, and going on it would end too early.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ABatchTrainedPerSampleLateInARun_KeepsTheRateReached()
    {
        const int Counted = 50, Late = 40; // 5 epochs of 10 batches
        var model = new CosineProbe();
        model.Paper.GetOptions().MaxIterations = 5;
        model.Paper.GetOptions().UseEarlyStopping = false;
        await Builder(model, Loader(40, differentShapes: true, sameShapeReads: Late * 4), new() { Seed = 3 }).BuildAsync();

        Assert.True(model.Updates > Counted, $"{model.Updates} updates");
        Assert.Equal(model.Updates, model.Rates.Count);
        for (int step = 0; step < model.Rates.Count; step++)
        {
            // Two samples of a shuffled batch can still have one shape, so the change comes at update 40 or a little later.
            double cosine = 1e-5 + 0.5 * (1e-3 - 1e-5) * (1.0 + Math.Cos(Math.PI * Math.Min(step, Counted) / Counted));
            if (step <= Late) Assert.Equal(cosine, model.Rates[step], 12);
            else Assert.InRange(model.Rates[step], cosine - 1e-15, model.Rates[step - 1]);
        }

        Assert.True(model.Rates[^1] > 5e-5, $"The rate went on falling to {model.Rates[^1]}.");
        Assert.Equal(model.Rates[^10], model.Rates[^1]);
    }

    /// <summary>
    /// Every kind of schedule, once its run's length becomes unknown, still finishes its warmup and then keeps the highest
    /// rate it reaches from there: it neither falls nor returns to an earlier peak.
    /// </summary>
    [Theory]
    [InlineData("Cosine")]
    [InlineData("OneCycle")]
    [InlineData("WarmLinear")]
    [InlineData("WarmCosine")]
    [InlineData("Polynomial")]
    [InlineData("MultiStep")]
    public void ALengthThatBecomesUnknown_NeverRaisesAFallenRate(string kind)
    {
        foreach (int from in new[] { 10, 60, 200, 259 })
        {
            var known = Optimizer(kind);
            known.BeginTrainingRun(Run, epochs: 12);
            var held = Optimizer(kind);
            held.BeginTrainingRun(Run, epochs: 12);
            for (int step = 0; step < from; step++)
            {
                known.OnBatchEnd();
                held.OnBatchEnd();
            }

            double highest = 0.0;
            bool settled = false;
            for (int step = from; step < 2 * Run; step++)
            {
                settled = settled || held.HoldRateInsteadOfDecaying();
                if (step < Run) highest = Math.Max(highest, known.GetCurrentLearningRate());
                Assert.Equal(highest, held.GetCurrentLearningRate(), 12);
                known.OnBatchEnd();
                held.OnBatchEnd();
            }
        }
    }

    /// <summary>A decay that does not depend on the run's length goes on when that length becomes unknown.</summary>
    [Fact]
    public void ALengthThatBecomesUnknown_LeavesAFixedDecayAlone()
    {
        var recipe = new PaperOptimizerAttribute(OptimizerKind.AdamW)
        {
            LearningRate = 1e-3, Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.9, Source = "Synthetic fixture",
        };
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFromRecipe<double, Tensor<double>, Tensor<double>>(new NeuralNetwork<double>(Architecture()), recipe));
        optimizer.BeginTrainingRun(Run, epochs: 12);
        for (int step = 0; step < 5; step++) optimizer.OnBatchEnd();
        Assert.True(optimizer.HoldRateInsteadOfDecaying());
        for (int step = 5; step < 20; step++) optimizer.OnBatchEnd();
        Assert.Equal(1e-3 * Math.Pow(0.9, 20), optimizer.GetCurrentLearningRate(), 12);
    }

    /// <summary>
    /// A run resumed inside an epoch, with a budget that ends inside another, counts the rest of its first epoch before the
    /// later ones: from update 35 to 45 of 10 an epoch it enters two epochs, from 32 to 38 one.
    /// </summary>
    [Theory(Timeout = 180000)]
    [InlineData(35, 45, SchedulerStepMode.StepPerEpoch, 2)]
    [InlineData(32, 38, SchedulerStepMode.StepPerEpoch, 1)]
    [InlineData(35, 45, SchedulerStepMode.StepPerBatch, 10)]
    public async Task ARunResumedInsideAnEpoch_SpansWhatIsLeft(int stop, int end, SchedulerStepMode mode, int left)
    {
        string root = Path.Combine(Path.GetTempPath(), "aidotnet-horizon-" + Guid.NewGuid().ToString("N"));
        try
        {
            async Task<CosineProbe> Train(int maxSteps, bool resume)
            {
                var model = new CosineProbe(mode);
                model.Paper.GetOptions().MaxIterations = 20;
                model.Paper.GetOptions().UseEarlyStopping = false;
                var checkpoints = new CheckpointManager<double, Tensor<double>, Tensor<double>>(root);
                checkpoints.ConfigureAutoCheckpointing(saveFrequency: 1, keepLast: 3, saveOnImprovement: false);
                await Builder(model, Loader(40), new() { Seed = 3, MaxSteps = maxSteps, ResumeFromLatestCheckpoint = resume })
                    .ConfigureCheckpointManager(checkpoints)
                    .BuildAsync();
                return model;
            }

            var first = await Train(stop, resume: false);
            Assert.Equal(stop, first.Updates);
            var resumed = await Train(end, resume: true);
            Assert.Equal(end - stop, resumed.Updates);

            // The schedule's steps are the updates, or the epochs ended, counted by the run itself.
            var schedule = Assert.IsType<CosineAnnealingLRScheduler>(resumed.Paper.LearningRateScheduler);
            Assert.Equal(schedule.CurrentStep, schedule.TMax);
            Assert.Equal(left, schedule.TMax - resumed.StepAtFirstUpdate);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>An autoencoder takes several updates in one <c>Train</c> call, and all of them count.</summary>
    [Fact(Timeout = 120000)]
    public async Task ATrainCallOfSeveralUpdates_CountsThemAll()
    {
        var optimizer = Optimizer("Cosine");
        var model = new CountingAutoencoder(optimizer, epochs: 3);
        optimizer.GetOptions().MaxIterations = 4;
        optimizer.GetOptions().UseEarlyStopping = false;
        var x = new Tensor<double>(Enumerable.Range(0, 400).Select(i => Math.Sin(i * 0.7)).ToArray(), new[] { 100, 4 });
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, x))
            .BuildAsync();

        Assert.True(model.Updates >= 12 && model.Updates % 3 == 0, $"{model.Updates} updates");
        Assert.Equal(model.Updates, Horizon(optimizer));
        Assert.Equal(1e-5, optimizer.GetCurrentLearningRate(), 12);
    }

    /// <summary>A run of unknown length does not go on with the decay an earlier run was fitted to.</summary>
    [Fact]
    public void AnUnknownLengthAfterAKnownOne_HoldsThePeakRate()
    {
        var optimizer = Optimizer("Cosine");
        optimizer.BeginTrainingRun(20, epochs: 1);
        for (int step = 0; step < 20; step++) optimizer.OnBatchEnd();
        Assert.Equal(1e-5, optimizer.GetCurrentLearningRate(), 12);
        optimizer.BeginTrainingRun(0, epochs: 0);
        for (int step = 0; step < 50; step++)
        {
            Assert.Equal(1e-3, optimizer.GetCurrentLearningRate(), 12);
            optimizer.OnBatchEnd();
        }
    }

    /// <summary>
    /// A schedule the caller configured is kept after loading, also when its type is the recipe's; saving it again keeps
    /// that. A recipe's is fitted, also from a file of an earlier version, which does not say whose it is.
    /// </summary>
    [Fact]
    public void ALoadedSchedule_KeepsItsOwner()
    {
        var configured = Optimizer("Cosine");
        configured.SetLearningRateScheduler(new CosineAnnealingLRScheduler(0.1, tMax: 50));
        var loaded = Optimizer("Cosine");
        loaded.Deserialize(configured.Serialize());
        var again = Optimizer("Cosine");
        again.Deserialize(loaded.Serialize());
        foreach (var optimizer in new[] { loaded, again })
        {
            optimizer.BeginTrainingRun(Run, epochs: 12);
            Assert.Equal(50, Horizon(optimizer));
            Assert.Equal(0.1, optimizer.GetCurrentLearningRate(), 12);
        }

        var recipes = Optimizer("Cosine");
        recipes.BeginTrainingRun(20, epochs: 1);
        byte[] saved = recipes.Serialize();
        foreach (byte[] state in new[] { saved, WithoutScheduleOwner(saved) })
        {
            var fitted = Optimizer("Cosine");
            fitted.Deserialize(state);
            fitted.BeginTrainingRun(Run, epochs: 12);
            Assert.Equal(Run, Horizon(fitted));
        }
    }

    /// <summary>
    /// UniAudio's Noam schedule states its peak rate and its model no width. It lost the decay when the run's length was known.
    /// </summary>
    [Fact]
    public void NoamWithoutAWidth_PeaksAtTheStatedRate_ThenDecays()
    {
        var recipe = typeof(AiDotNet.TextToSpeech.CodecBased.UniAudio<>).GetCustomAttribute<PaperOptimizerAttribute>()!;
        using var network = new NeuralNetwork<double>(Architecture());
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFromRecipe<double, Tensor<double>, Tensor<double>>(network, recipe));
        optimizer.BeginTrainingRun(Run, epochs: 1);

        const int Warmup = Run / 10;
        for (int step = 1; step <= Run; step++)
        {
            double expected = 1e-4 * Math.Min((double)step / Warmup, Math.Sqrt((double)Warmup / step));
            Assert.Equal(expected, optimizer.GetCurrentLearningRate(), 15);
            optimizer.OnBatchEnd();
        }
    }

    /// <summary>An invalid rate or decay stops a model before its first step, however its optimizer is built.</summary>
    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(-0.1)]
    public void AnInvalidRateOrDecay_IsRejected(double value)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1) { RandomSeed = 7 };
        AiDotNet.TextToSpeech.CodecBased.SPEARTTSOptions Spear(double rate, double decay)
        {
            var options = AiDotNet.Tests.TextToSpeech.SPEARTTSPaperTests.Tiny();
            options.LearningRate = rate;
            options.WeightDecay = decay;
            return options;
        }

        object? SpearOptimizer(double rate, double decay)
        {
            using var model = new AiDotNet.TextToSpeech.CodecBased.SPEARTTS<double>(architecture, Spear(rate, decay));
            return typeof(AiDotNet.TextToSpeech.CodecBased.SPEARTTS<double>)
                .GetMethod("StageOptimizer", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(model, null);
        }

        Assert.NotNull(SpearOptimizer(0.0, 0.0)); // Zero asks for Adafactor's relative step.
        Assert.IsType<ArgumentOutOfRangeException>(
            Assert.Throws<TargetInvocationException>(() => SpearOptimizer(value, 0.0)).InnerException);
        Assert.IsType<ArgumentOutOfRangeException>(
            Assert.Throws<TargetInvocationException>(() => SpearOptimizer(0.0, value)).InnerException);

        Assert.Throws<ArgumentOutOfRangeException>(() => new AiDotNet.VisionLanguage.Encoders.Florence2<double>(
            architecture, new AiDotNet.VisionLanguage.Encoders.Florence2Options { MaxOutputTokens = 64, WeightDecay = value }));

        using var llama = AiDotNet.Tests.TextToSpeech.LlamaOmniFixture.Tts<double>();
        ((AiDotNet.TextToSpeech.MultiModal.LlamaOmniOptions)llama.GetOptions()).WeightDecay = value;
        AssertRejected(llama, "StageOptimizer");

        // Each of its three optimizers has a rate of its own.
        foreach (var (build, set) in new (string, Action<AiDotNet.Video.Options.RealViformerOptions>)[]
        {
            ("BuildPaperOptimizer", o => o.LearningRate = value),
            ("BuildAdversarialOptimizer", o => o.AdversarialLearningRate = value),
            ("BuildDiscriminatorOptimizer", o => o.DiscriminatorLearningRate = value),
        })
        {
            var options = new AiDotNet.Video.Options.RealViformerOptions
            {
                Seed = 1, NumFeatures = 8, NumBlocks = new[] { 1, 1, 1, 1 }, Heads = new[] { 1, 1, 1 }, MergeHeads = 1,
                SqueezeFactor = 2, DiscriminatorChannels = 4, NumFrames = 2, PerceptualWeight = 0,
            };
            set(options);
            using var model = new AiDotNet.Video.Enhancement.RealViformer<double>(new NeuralNetworkArchitecture<double>(
                InputType.FourDimensional, NeuralNetworkTaskType.Regression,
                inputFrames: 2, inputDepth: 3, inputHeight: 8, inputWidth: 8, outputSize: 3), options);
            AssertRejected(model, build);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => new AiDotNet.Finance.Trading.Agents.FinancialDQNAgent<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 3),
            new FinancialDQNAgentOptions<double> { StateSize = 4, ActionSize = 3, LearningRate = value }));

        // Networks that take the default Adam at their options' rate.
        foreach (var create in new Func<IOwnTrainingSetup<double>>[]
        {
            () => new AiDotNet.NeuralRadianceFields.Models.NeRF<double>(options: new() { LearningRate = value }),
            () => new AiDotNet.PointCloud.Models.DGCNN<double>(new DGCNNOptions { LearningRate = value }),
            () => new AiDotNet.PointCloud.Models.PointNet<double>(new PointNetOptions { LearningRate = value }),
        })
        {
            var model = create();
            using var owned = model as IDisposable;
            Assert.Throws<ArgumentOutOfRangeException>(() => model.ResolveTrainingOptimizer());
        }

        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            using var model = new AiDotNet.NeuralRadianceFields.Models.InstantNGP<double>(new()
            {
                LearningRate = value, HashTableSize = 64, NumLevels = 2, FinestResolution = 32, OccupancyGridResolution = 4,
            });
            model.ResolveTrainingOptimizer();
        });
    }

    private static void AssertRejected(object model, string buildsOptimizer)
    {
        var build = model.GetType().GetMethod(buildsOptimizer, BindingFlags.Instance | BindingFlags.NonPublic)!;
        Assert.IsType<ArgumentOutOfRangeException>(
            Assert.Throws<TargetInvocationException>(() => build.Invoke(model, null)).InnerException);
    }

    private static int Horizon(GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer)
        => Assert.IsType<CosineAnnealingLRScheduler>(optimizer.LearningRateScheduler).TMax;

    // The marker, preceded by its length in one byte, and the flag after it.
    private static byte[] WithoutScheduleOwner(byte[] state)
    {
        byte[] marker = System.Text.Encoding.UTF8.GetBytes("AiDotNet.LearningRateScheduleOwner.v1");
        int at = Enumerable.Range(0, state.Length - marker.Length)
            .Single(start => state.Skip(start).Take(marker.Length).SequenceEqual(marker));
        return state.Take(at - 1).Concat(state.Skip(at + marker.Length + 1)).ToArray();
    }

    private static AiModelBuilder<double, Tensor<double>, Tensor<double>> Builder(
        CosineProbe model, StreamingDataLoader<double, Tensor<double>, Tensor<double>> loader,
        StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> options)
    {
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(model).ConfigureDataLoader(loader, options);
        return builder;
    }

    // Batches of 4 samples of shape [4], or alternately [1, 4] and [2, 4].
    private static StreamingDataLoader<double, Tensor<double>, Tensor<double>> Loader(
        int samples, bool differentShapes = false, int sameShapeReads = 0)
    {
        int reads = 0;
        return new(samples, (index, _) =>
        {
            int rows = Interlocked.Increment(ref reads) <= sameShapeReads ? 1 : 1 + index % 2;
            var x = Enumerable.Range(0, differentShapes ? rows * 4 : 4).Select(i => Math.Sin(index + i * 0.7)).ToArray();
            return Task.FromResult(differentShapes
                ? (new Tensor<double>(x, new[] { rows, 4 }), new Tensor<double>(new[] { rows, 1 }))
                : (new Tensor<double>(x, new[] { 4 }), new Tensor<double>(new[] { 1 })));
        }, batchSize: 4);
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

    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, MinLearningRate = 1e-5,
                    Schedule = LearningRateSchedulerType.CosineAnnealing, Source = "Synthetic fixture")]
    private sealed class CosineProbe : NeuralNetwork<double>
    {
        public CosineProbe(SchedulerStepMode mode = SchedulerStepMode.StepPerBatch) : base(Architecture())
        {
            Paper = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
                mode == SchedulerStepMode.StepPerBatch
                    ? PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(this)
                    : PaperOptimizerFactory.CreateFromRecipe<double, Tensor<double>, Tensor<double>>(this,
                        new PaperOptimizerAttribute(OptimizerKind.AdamW)
                        {
                            LearningRate = 1e-3, MinLearningRate = 1e-5, Schedule = LearningRateSchedulerType.CosineAnnealing,
                            ScheduleStepMode = mode, Source = "Synthetic fixture",
                        }));
            SetBaseTrainOptimizer(Paper);
        }

        public GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Paper { get; }

        public List<double> Rates { get; } = new();

        public int Updates { get; private set; }

        public int StepAtFirstUpdate { get; private set; }

        protected override void OnOptimizerStepEnded(bool succeeded)
        {
            base.OnOptimizerStepEnded(succeeded);
            if (succeeded) Updates++;
        }

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            if (Rates.Count == 0) StepAtFirstUpdate = Paper.LearningRateScheduler!.CurrentStep;
            Rates.Add(Paper.GetCurrentLearningRate());
            base.Train(input, expectedOutput);
        }
    }

    private sealed class CountingAutoencoder : Autoencoder<double>
    {
        public CountingAutoencoder(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> optimizer, int epochs)
            : base(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 4),
                optimizer, options: new AiDotNet.NeuralNetworks.Options.AutoencoderOptions { Epochs = epochs })
            => SetBaseTrainOptimizer(optimizer);

        public int Updates { get; private set; }

        protected override void OnOptimizerStepEnded(bool succeeded)
        {
            base.OnOptimizerStepEnded(succeeded);
            if (succeeded) Updates++;
        }
    }
}
