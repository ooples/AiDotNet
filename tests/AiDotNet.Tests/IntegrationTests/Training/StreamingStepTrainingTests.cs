using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TrainingMonitoring;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// Step-level streaming training through the facade (<c>ConfigureDataLoader(loader, StreamingTrainingOptions)</c>): the resumed run must be
/// indistinguishable from an uninterrupted one, a WSD run must be extendable, held-out validation must be logged,
/// and a configured learning-rate scheduler must actually drive training.
/// </summary>
public class StreamingStepTrainingTests : IDisposable
{
    private const int InDim = 4;
    private const int N = 40;
    private const int BatchSize = 4;          // 10 batches per epoch
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidotnet-streaming-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static (Tensor<float>[] x, Tensor<float>[] y) Data(int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>[N];
        var y = new Tensor<float>[N];
        for (int i = 0; i < N; i++)
        {
            var xi = new Tensor<float>(new[] { InDim });
            float target = 0.05f;
            for (int d = 0; d < InDim; d++)
            {
                float v = (float)(rng.NextDouble() * 2 - 1);
                xi[d] = v;
                target += (d % 2 == 0 ? 0.5f : -0.3f) * v;
            }
            x[i] = xi;
            y[i] = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { target }));
        }
        return (x, y);
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader(int seed)
    {
        var (x, y) = Data(seed);
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            N, (i, _) => Task.FromResult((x[i], y[i])), BatchSize);
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(
        int epochs, ILearningRateScheduler? scheduler = null, SchedulerStepMode stepMode = SchedulerStepMode.StepPerBatch)
    {
        var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.02,
            MaxIterations = epochs,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            LearningRateScheduler = scheduler,
            SchedulerStepMode = stepMode,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>()
        };
        return new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options);
    }

    private static FeedForwardNeuralNetwork<float> Model(AdamOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim, outputSize: 1, layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>());
    }

    private static Tensor<float> Stack(Tensor<float>[] rows)
    {
        int width = rows[0].Length;
        var data = new float[rows.Length * width];
        for (int i = 0; i < rows.Length; i++) rows[i].Data.Span.CopyTo(data.AsSpan(i * width, width));
        return new Tensor<float>(new[] { rows.Length, width }, new Vector<float>(data));
    }


    /// <summary>A fixed initial weight vector shared by every run, so runs differ only in how they were trained.</summary>
    private static Vector<float> InitialWeights()
    {
        var probe = Model(Optimizer(1));
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var w = new float[probe.GetParameters().Length];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
        return new Vector<float>(w);
    }

    private CheckpointManager<float, Tensor<float>, Tensor<float>> Checkpoints(string name, int saveEvery)
    {
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(Path.Combine(_root, name));
        manager.ConfigureAutoCheckpointing(saveFrequency: saveEvery, keepLast: 3, saveOnImprovement: false);
        return manager;
    }

    private static async Task<(FeedForwardNeuralNetwork<float> Model, AdamOptimizer<float, Tensor<float>, Tensor<float>> Opt)> Train(
        long maxSteps,
        bool resume,
        CheckpointManager<float, Tensor<float>, Tensor<float>>? checkpoints,
        Vector<float> init,
        ILearningRateScheduler? scheduler = null,
        bool useConfiguredSchedulerOnResume = false,
        int seed = 1234,
        ITrainingMonitor<float>? monitor = null,
        IStreamingDataLoader<float, Tensor<float>, Tensor<float>>? validation = null,
        int validateEvery = 0,
        IDataTransformer<float, Tensor<float>, Tensor<float>>? featureTransform = null)
    {
        var optimizer = Optimizer(epochs: 100, scheduler);
        var model = Model(optimizer);
        model.SetParameters(init.Clone());
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = seed,
                MaxSteps = maxSteps,
                ResumeFromLatestCheckpoint = resume,
                UseConfiguredSchedulerOnResume = useConfiguredSchedulerOnResume,
                ValidationLoader = validation,
                ValidateEveryNSteps = validateEvery,
            });
        if (checkpoints is not null) builder.ConfigureCheckpointManager(checkpoints);
        if (monitor is not null) builder.ConfigureTrainingMonitor(monitor);
        if (featureTransform is not null) builder.ConfigurePreprocessing(featureTransform);
        await builder.BuildAsync();
        return (model, optimizer);
    }

    private static double MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    [Fact(Timeout = 180000)]
    public async Task StoppedAndResumedRun_MatchesUninterruptedRun()
    {
        await Task.Yield();
        var init = InitialWeights();
        // 25 steps crosses an epoch boundary (10 batches/epoch) on both sides of the stop at step 13.
        var straight = await Train(25, resume: false, Checkpoints("straight", saveEvery: 1000), init,
            new WarmupStableDecayScheduler(0.02, warmupSteps: 5, decayStartStep: 15, decaySteps: 10));

        var ckpt = Checkpoints("resumed", saveEvery: 4);
        var first = await Train(13, resume: true, ckpt, init,
            new WarmupStableDecayScheduler(0.02, warmupSteps: 5, decayStartStep: 15, decaySteps: 10));
        // The comparison is only meaningful if training moved the weights between the stop and the end.
        Assert.True(MaxAbsDiff(first.Model.GetParameters(), straight.Model.GetParameters()) > 1e-3,
            "the stop point must differ from the end point, or the equality below proves nothing");

        // A NEW model object with a DIFFERENT starting point: everything must come from the checkpoint.
        var scrambled = new Vector<float>(Enumerable.Repeat(0.123f, init.Length).ToArray());
        var resumed = await Train(25, resume: true, Checkpoints("resumed", saveEvery: 4), scrambled,
            new WarmupStableDecayScheduler(0.02, warmupSteps: 5, decayStartStep: 15, decaySteps: 10));

        Assert.True(MaxAbsDiff(resumed.Model.GetParameters(), straight.Model.GetParameters()) < 1e-6,
            "resumed run diverged from the uninterrupted run");
        Assert.Equal(straight.Opt.GetCurrentLearningRate(), resumed.Opt.GetCurrentLearningRate(), 12);
    }

    [Fact(Timeout = 180000)]
    public async Task StoppedAndResumedRun_OnTheFusedPath_ContinuesTheOptimizerExactly()
    {
        // Without a scheduler the builder trains on the FUSED compiled path, where Adam's moments and step counter
        // live inside the compiled plan rather than the optimizer object. The checkpoint must carry the plan's state:
        // before it did, the resumed run restarted Adam and diverged on its very first step.
        await Task.Yield();
        var init = InitialWeights();
        var straight = await Train(25, resume: false, Checkpoints("fused-straight", saveEvery: 1000), init);

        // Guard against a vacuous pass: this test is about the fused path, so prove the run took it. The eager tape
        // path advances the optimizer's own step counter; the fused path leaves it at zero.
        var tapeStep = typeof(AdamOptimizer<float, Tensor<float>, Tensor<float>>).GetField(
            "_tapeStep", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("AdamOptimizer has no _tapeStep field");
        Assert.Equal(0, Assert.IsType<int>(tapeStep.GetValue(straight.Opt)));

        var first = await Train(13, resume: true, Checkpoints("fused-resumed", saveEvery: 4), init);
        Assert.True(MaxAbsDiff(first.Model.GetParameters(), straight.Model.GetParameters()) > 1e-3,
            "the stop point must differ from the end point, or the equality below proves nothing");

        var scrambled = new Vector<float>(Enumerable.Repeat(0.123f, init.Length).ToArray());
        var resumed = await Train(25, resume: true, Checkpoints("fused-resumed", saveEvery: 4), scrambled);
        Assert.True(MaxAbsDiff(resumed.Model.GetParameters(), straight.Model.GetParameters()) == 0.0,
            "resumed fused run diverged from the uninterrupted run by " +
            $"{MaxAbsDiff(resumed.Model.GetParameters(), straight.Model.GetParameters())}");
    }

    [Fact(Timeout = 180000)]
    public async Task FusedCheckpoint_Resumed_ReportsTheResumedPlanStep_AndALivePlan()
    {
        // After a checkpoint import the plan continues from the checkpoint's optimizer step. The #1822 probe evaluates
        // the learning-rate schedule at that step, so it must read it from the plan (it used to mark it unknown), and
        // the plan it verifies must be updating this model's own tensors.
        await Task.Yield();
        var init = InitialWeights();
        var fused = await Train(13, resume: false, Checkpoints("fused-plan-step", saveEvery: 1000), init);
        byte[] optimizerState = fused.Opt.Serialize();

        var optimizer = Optimizer(epochs: 100);
        var model = Model(optimizer);
        model.SetParameters(fused.Model.GetParameters());
        model.SetBaseTrainOptimizer(optimizer);
        optimizer.Deserialize(optimizerState);
        var (x, y) = Data(1);
        model.Train(Stack(x.Take(BatchSize).ToArray()), Stack(y.Take(BatchSize).ToArray()));

        Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<float>.TryGetPlanOptimizerStep(out int step),
            "the resumed plan's optimizer step was not readable");
        Assert.True(step > 1, $"the resumed plan reported step {step}, as if the optimizer had restarted");

        var live = model.Layers.OfType<AiDotNet.Interfaces.ITrainableLayer<float>>()
            .SelectMany(layer => layer.GetTrainableParameters()).ToList();
        Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlanTrainsLiveParameters(live),
            "the plan does not report this model's live parameter tensors");
        var foreign = live.Select(parameter => new Tensor<float>(parameter.Shape.ToArray())).ToList();
        Assert.False(AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlanTrainsLiveParameters(foreign),
            "a plan compared against tensors it does not train was reported as attached");
    }

    [Fact(Timeout = 180000)]
    public async Task FusedCheckpoint_Resumed_PerEpochSchedule_KeepsReachingTheRestoredPlan()
    {
        // A per-epoch schedule reaches the plan as an external rate the optimizer sets at each epoch end. Importing a
        // checkpoint rebuilds the plan's schedules, so the optimizer must drive the restored one; it used to keep
        // setting the instance the import replaced, and the resumed plan stayed at the checkpointed rate.
        await Task.Yield();
        var (x, y) = Data(1);
        var batchX = Stack(x.Take(BatchSize).ToArray());
        var batchY = Stack(y.Take(BatchSize).ToArray());
        StepLRScheduler Halving() => new StepLRScheduler(0.02, stepSize: 1, gamma: 0.5);

        var sourceOptimizer = Optimizer(epochs: 100, Halving(), SchedulerStepMode.StepPerEpoch);
        var source = Model(sourceOptimizer);
        source.SetParameters(InitialWeights());
        source.SetBaseTrainOptimizer(sourceOptimizer);
        for (int i = 0; i < 3; i++) source.Train(batchX, batchY);
        sourceOptimizer.OnEpochEnd();
        byte[] optimizerState = sourceOptimizer.Serialize();

        var optimizer = Optimizer(epochs: 100, Halving(), SchedulerStepMode.StepPerEpoch);
        var model = Model(optimizer);
        model.SetParameters(source.GetParameters());
        model.SetBaseTrainOptimizer(optimizer);
        optimizer.Deserialize(optimizerState);
        model.Train(batchX, batchY);
        Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<float>.TryGetPlanOptimizerStep(out _),
            "the resumed run did not take the fused path, so there is no restored plan to check");

        double before = optimizer.GetCurrentLearningRate();
        optimizer.OnEpochEnd();
        double after = optimizer.GetCurrentLearningRate();
        Assert.True(after < before, $"the epoch end did not move the host rate ({before} -> {after})");

        var schedules = AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlanLearningRateSchedules();
        Assert.NotNull(schedules);
        var external = Assert.IsType<AiDotNet.Tensors.Engines.Compilation.ExternalLrSchedule>(Assert.Single(schedules));
        Assert.Equal(after, external.LearningRate, 12);
    }

    [Fact(Timeout = 180000)]
    public async Task FusedCheckpoint_ResumedOnTheEagerPath_ContinuesThePlanMomentsExactly()
    {
        // A checkpoint written by the compiled plan, resumed on the eager path, must continue the plan's Adam moments
        // and step count: the eager steps match the compiled continuation from the same checkpoint, parameters and
        // moments, step by step. (It used to refuse; before that it restarted Adam.)
        await Task.Yield();
        var init = InitialWeights();
        var fused = await Train(13, resume: false, Checkpoints("fused-to-eager", saveEvery: 1000), init);
        byte[] optimizerState = fused.Opt.Serialize();
        var weights = fused.Model.GetParameters();
        Assert.NotNull(PendingFused(optimizerState));

        var compiled = Restore(weights, optimizerState, fusedEnabled: true);
        var eager = Restore(weights, optimizerState, fusedEnabled: false);
        AssertSameTrajectory(compiled, eager, steps: 4, compiledRuns: true);
    }

    [Fact(Timeout = 180000)]
    public async Task EagerCheckpoint_ResumedOnTheCompiledPath_ContinuesTheEagerMomentsOnEveryStep()
    {
        // The compiled plan must take over the eager moments and step count, on its first step and every one after.
        // A plan that declined the first step and then started with fresh moments matched an eager continuation for
        // that one step only, and restarted Adam from the second.
        await Task.Yield();
        var (x, y) = Data(1);
        var bx = Stack(x.Take(BatchSize).ToArray());
        var by = Stack(y.Take(BatchSize).ToArray());

        var sourceOptimizer = Optimizer(epochs: 100);
        var source = Model(sourceOptimizer);
        source.SetParameters(InitialWeights());
        source.SetBaseTrainOptimizer(sourceOptimizer);
        source.FusedSession.IsDisabled = true;
        for (int i = 0; i < 5; i++) source.Train(bx, by);
        Assert.True(TapeStep(sourceOptimizer) == 5, "the source optimizer did not take five eager steps");
        byte[] eagerState = sourceOptimizer.Serialize();
        Assert.Null(PendingFused(eagerState));

        var compiled = Restore(source.GetParameters(), eagerState, fusedEnabled: true);
        var eager = Restore(source.GetParameters(), eagerState, fusedEnabled: false);
        AssertSameTrajectory(compiled, eager, steps: 4, compiledRuns: true);
    }

    /// <summary>How far the CPU compiled step and the eager tape step may round apart over a few steps.</summary>
    private const double PathRounding = 1e-5;

    private (FeedForwardNeuralNetwork<float> Model, AdamOptimizer<float, Tensor<float>, Tensor<float>> Opt) Restore(
        Vector<float> weights, byte[] optimizerState, bool fusedEnabled)
    {
        var optimizer = Optimizer(epochs: 100);
        var model = Model(optimizer);
        model.SetParameters(weights.Clone());
        model.SetBaseTrainOptimizer(optimizer);
        optimizer.Deserialize(optimizerState);
        if (!fusedEnabled) model.FusedSession.IsDisabled = true;
        return (model, optimizer);
    }

    /// <summary>
    /// Steps both models on the same batches and requires identical parameters after every step and identical Adam
    /// moments and step count at the end. The compiled model must run every step on the compiled path.
    /// </summary>
    private static void AssertSameTrajectory(
        (FeedForwardNeuralNetwork<float> Model, AdamOptimizer<float, Tensor<float>, Tensor<float>> Opt) compiled,
        (FeedForwardNeuralNetwork<float> Model, AdamOptimizer<float, Tensor<float>, Tensor<float>> Opt) eager,
        int steps,
        bool compiledRuns)
    {
        var (x, y) = Data(1);
        for (int step = 0; step < steps; step++)
        {
            var bx = Stack(x.Skip(step * BatchSize).Take(BatchSize).ToArray());
            var by = Stack(y.Skip(step * BatchSize).Take(BatchSize).ToArray());
            AiDotNet.Training.CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            compiled.Model.Train(bx, by);
            long fusedSteps = AiDotNet.Training.CompiledTapeTrainingStep<float>.GetFusedStepCount();
            eager.Model.Train(bx, by);
            // The CPU compiled step and the eager tape round differently in the last bits (~1e-7 here, from a fresh
            // optimizer too); an optimizer restart moves a parameter by about the learning rate (0.02).
            double diff = MaxAbsDiff(compiled.Model.GetParameters(), eager.Model.GetParameters());
            Assert.True(diff <= PathRounding, $"step {step}: compiled and eager parameters diverged by {diff}");
            if (compiledRuns)
                Assert.True(fusedSteps == 1, $"step {step}: the compiled model did not run on the compiled path");
        }

        var order = AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(compiled.Model.Layers);
        var a = MomentsOf(compiled.Opt.Serialize(), order);
        var b = MomentsOf(eager.Opt.Serialize(), AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(eager.Model.Layers));
        Assert.Equal(b.Step, a.Step);
        Assert.Equal(b.Moments.Keys.OrderBy(k => k), a.Moments.Keys.OrderBy(k => k));
        foreach (var (field, entries) in b.Moments)
        {
            Assert.Equal(entries.Keys.OrderBy(k => k), a.Moments[field].Keys.OrderBy(k => k));
            foreach (var (index, values) in entries)
            {
                var other = a.Moments[field][index];
                Assert.Equal(values.Length, other.Length);
                double worst = values.Zip(other, (l, r) => (double)Math.Abs(l - r)).Max();
                double scale = values.Max(v => (double)Math.Abs(v));
                Assert.True(worst <= PathRounding * Math.Max(1.0, scale), $"{field}[{index}] differs between the paths by {worst}");
            }
        }
    }

    /// <summary>
    /// The optimizer step count and per-parameter moments a serialized optimizer carries, in eager form whichever path
    /// wrote it: a compiled-plan payload is moved to the eager layout (by <paramref name="planOrder"/>) first.
    /// </summary>
    private static (int Step, Dictionary<string, Dictionary<int, float[]>> Moments) MomentsOf(
        byte[] serialized, IReadOnlyList<Tensor<float>> planOrder)
    {
        var copy = Optimizer(epochs: 100);
        copy.Deserialize(serialized);
        copy.MaterializePendingFusedOptimizerStateToEager(planOrder);
        Assert.Null(copy.PeekPendingFusedOptimizerState());
        var field = typeof(GradientBasedOptimizerBase<float, Tensor<float>, Tensor<float>>).GetField(
            "_pendingTapeTensorStates", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        var pending = (Dictionary<string, Dictionary<int, Tensor<float>>>)field.GetValue(copy)!;
        var moments = pending.ToDictionary(kv => kv.Key, kv => kv.Value.ToDictionary(e => e.Key, e => e.Value.ToArray()));
        Assert.NotEmpty(moments);
        return (TapeStep(copy), moments);
    }

    private static byte[]? PendingFused(byte[] serialized)
    {
        var copy = Optimizer(epochs: 100);
        copy.Deserialize(serialized);
        return copy.PeekPendingFusedOptimizerState()?.ToArray();
    }

    [Fact(Timeout = 180000)]
    public async Task FusedCheckpoint_ThenReset_TrainsExactlyLikeAFreshOptimizer()
    {
        // Reset() must discard a restored fused checkpoint that is still waiting to be imported. Otherwise the next
        // plan would resume the checkpoint's moments, and on the eager path the pending state would refuse to train.
        await Task.Yield();
        var init = InitialWeights();
        var fused = await Train(13, resume: false, Checkpoints("fused-then-reset", saveEvery: 1000), init);
        byte[] optimizerState = fused.Opt.Serialize();
        var (x, y) = Data(1);
        var batchX = Stack(x.Take(BatchSize).ToArray());
        var batchY = Stack(y.Take(BatchSize).ToArray());

        FeedForwardNeuralNetwork<float> EagerModel(bool restoreThenReset)
        {
            var optimizer = Optimizer(epochs: 100);
            var model = Model(optimizer);
            model.SetParameters(fused.Model.GetParameters());
            model.SetBaseTrainOptimizer(optimizer);
            if (restoreThenReset)
            {
                optimizer.Deserialize(optimizerState);
                optimizer.Reset();
            }

            // The eager path is where a leftover pending checkpoint shows: it refuses to train.
            model.FusedSession.IsDisabled = true;
            return model;
        }

        var reset = EagerModel(restoreThenReset: true);
        var fresh = EagerModel(restoreThenReset: false);
        reset.Train(batchX, batchY);
        fresh.Train(batchX, batchY);

        Assert.Equal(fresh.GetParameters().ToArray(), reset.GetParameters().ToArray());
    }
    [Fact(Timeout = 180000)]
    public async Task FusedCheckpoint_WhoseImportFails_IsRefusedRatherThanRestartingTheOptimizer()
    {
        // A fused-plan payload that cannot be installed must stay pending: the fused step falls back to the eager
        // path, and the eager path must then refuse instead of restarting Adam from nothing.
        await Task.Yield();
        var init = InitialWeights();
        var fused = await Train(13, resume: false, Checkpoints("fused-bad-import", saveEvery: 1000), init);
        byte[] optimizerState = fused.Opt.Serialize();

        var (x, y) = Data(1);
        FeedForwardNeuralNetwork<float> Restore(byte[] payload)
        {
            var optimizer = Optimizer(epochs: 100);
            var model = Model(optimizer);
            model.SetParameters(fused.Model.GetParameters());
            model.SetBaseTrainOptimizer(optimizer);
            optimizer.Deserialize(payload);
            return model;
        }

        // Control: the intact payload imports into the fused plan and the step runs, so the refusal below is caused
        // by the corruption and nothing else.
        var intact = Restore((byte[])optimizerState.Clone());
        intact.Train(Stack(x.Take(BatchSize).ToArray()), Stack(y.Take(BatchSize).ToArray()));

        // Corrupt the compiled-plan payload's magic ("AOPT") so ImportOptimizerState rejects it.
        int magic = IndexOf(optimizerState, new byte[] { 0x41, 0x4F, 0x50, 0x54 });
        Assert.True(magic >= 0, "the checkpoint must carry a fused-plan payload");
        optimizerState[magic] = (byte)'X';

        var corrupted = Restore(optimizerState);
        var ex = Assert.Throws<InvalidOperationException>(
            () => corrupted.Train(Stack(x.Take(BatchSize).ToArray()), Stack(y.Take(BatchSize).ToArray())));
        // The PENDING-state refusal specifically: the failed import left the fused payload uninstalled, and the eager
        // fallback refused to restart the optimizer. (Other fused refusals share the words "fused compiled training".)
        Assert.Contains("restored from a checkpoint written during fused compiled training", ex.Message);
    }

    [Fact(Timeout = 180000)]
    public async Task EagerCheckpoint_ResumedWithFusedEnabled_ContinuesFromTheRestoredEagerMoments()
    {
        // The mirror case: moments written on the eager path live in the optimizer. The fused plan takes them over, so
        // the resumed step matches an eager continuation from the same checkpoint exactly, instead of restarting Adam
        // inside a fresh plan.
        await Task.Yield();
        var (x, y) = Data(1);
        var bx = Stack(x.Take(BatchSize).ToArray());
        var by = Stack(y.Take(BatchSize).ToArray());

        var sourceOptimizer = Optimizer(epochs: 100);
        var source = Model(sourceOptimizer);
        source.SetParameters(InitialWeights());
        source.SetBaseTrainOptimizer(sourceOptimizer);
        source.FusedSession.IsDisabled = true;
        for (int i = 0; i < 5; i++) source.Train(bx, by);
        // Positive control 1: the source really trained on the eager path, so the checkpoint carries eager moments.
        Assert.True(TapeStep(sourceOptimizer) > 0, "the source optimizer never took an eager step");
        byte[] eagerState = sourceOptimizer.Serialize();
        var weights = source.GetParameters();

        FeedForwardNeuralNetwork<float> Restore(bool fused)
        {
            var optimizer = Optimizer(epochs: 100);
            var model = Model(optimizer);
            model.SetParameters(weights.Clone());
            model.SetBaseTrainOptimizer(optimizer);
            optimizer.Deserialize(eagerState);
            if (!fused) model.FusedSession.IsDisabled = true;
            return model;
        }

        // Positive control 2: fused training is available for this model and data, so the decline below is a decision
        // about the restored eager state, not a fused path that could never engage.
        var freshOptimizer = Optimizer(epochs: 100);
        var fresh = Model(freshOptimizer);
        fresh.SetParameters(weights.Clone());
        fresh.SetBaseTrainOptimizer(freshOptimizer);
        AiDotNet.Training.CompiledTapeTrainingStep<float>.ResetFusedStepCount();
        fresh.Train(bx, by);
        Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<float>.GetFusedStepCount() > 0, "the fused path never engages here");

        var eagerContinuation = Restore(fused: false);
        eagerContinuation.Train(bx, by);
        var withFusedEnabled = Restore(fused: true);
        withFusedEnabled.Train(bx, by);
        // Within the CPU compiled-vs-eager rounding (see PathRounding); a discarded moment set moves by ~the rate.
        Assert.True(MaxAbsDiff(withFusedEnabled.GetParameters(), eagerContinuation.GetParameters()) <= PathRounding,
            "resuming an eager checkpoint with fused enabled discarded the restored moments; diverged by " +
            $"{MaxAbsDiff(withFusedEnabled.GetParameters(), eagerContinuation.GetParameters())}");
    }

    private static int TapeStep(object optimizer)
    {
        for (var type = optimizer.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField("_tapeStep",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            if (field?.GetValue(optimizer) is int step) return step;
        }
        throw new InvalidOperationException($"{optimizer.GetType().Name} has no _tapeStep field");
    }

    private static int IndexOf(byte[] haystack, byte[] needle)
    {
        for (int i = 0; i <= haystack.Length - needle.Length; i++)
        {
            int j = 0;
            while (j < needle.Length && haystack[i + j] == needle[j]) j++;
            if (j == needle.Length) return i;
        }
        return -1;
    }

    [Fact(Timeout = 180000)]
    public async Task Training_IsIdenticalWhetherStepsRunOnOneThreadOrHopBetweenThreads()
    {
        await Task.Yield();
        // An await between two steps resumes on an arbitrary pool thread (the streaming builder awaits every
        // batch). The compiled plan, Adam's moments and its bias-correction step count used to be per-thread,
        // so a hop gave the step a fresh or stale plan and identical runs drifted by a full learning-rate step.
        var (x, y) = Data(1);
        var init = InitialWeights();
        var batches = Enumerable.Range(0, 13).Select(step =>
        {
            int start = (step * BatchSize) % (N - BatchSize + 1);
            return (X: Stack(x.Skip(start).Take(BatchSize).ToArray()), Y: Stack(y.Skip(start).Take(BatchSize).ToArray()));
        }).ToArray();

        FeedForwardNeuralNetwork<float> Fresh()
        {
            var optimizer = Optimizer(100);
            var model = Model(optimizer);
            model.SetParameters(init.Clone());
            model.SetBaseTrainOptimizer(optimizer);
            return model;
        }

        var sameThread = Fresh();
        foreach (var (bx, by) in batches) sameThread.Train(bx, by);
        var reference = sameThread.GetParameters();

        // Two dedicated threads, alternating every step. Task.Run could legally reuse one pool thread for every step
        // (each is awaited before the next starts), which would let per-thread state pass unnoticed.
        using var even = new SingleThreadWorker();
        using var odd = new SingleThreadWorker();
        Assert.NotEqual(even.ThreadId, odd.ThreadId);

        var hopping = Fresh();
        for (int step = 0; step < batches.Length; step++)
        {
            var (bx, by) = batches[step];
            (step % 2 == 0 ? even : odd).Run(() => hopping.Train(bx, by));
        }

        Assert.True(MaxAbsDiff(hopping.GetParameters(), reference) == 0.0,
            "training that alternated between two threads diverged from the single-thread run by " +
            $"{MaxAbsDiff(hopping.GetParameters(), reference)}");
    }

    /// <summary>Runs work items one at a time on its own dedicated thread.</summary>
    private sealed class SingleThreadWorker : IDisposable
    {
        private readonly System.Collections.Concurrent.BlockingCollection<(Action Work, TaskCompletionSource<bool> Done)> _queue = new();
        private readonly System.Threading.Thread _thread;

        public SingleThreadWorker()
        {
            _thread = new System.Threading.Thread(() =>
            {
                foreach (var (work, done) in _queue.GetConsumingEnumerable())
                {
                    try { work(); done.SetResult(true); }
                    catch (Exception ex) { done.SetException(ex); }
                }
            }) { IsBackground = true };
            _thread.Start();
        }

        public int ThreadId => _thread.ManagedThreadId;

        public void Run(Action work)
        {
            var done = new TaskCompletionSource<bool>();
            _queue.Add((work, done));
            done.Task.GetAwaiter().GetResult();
        }

        public void Dispose()
        {
            _queue.CompleteAdding();
            _thread.Join();
            _queue.Dispose();
        }
    }


    /// <summary>
    /// Subtracts the mean of whichever batch it was fitted on. Fitting on a different batch gives a different
    /// shift, so a resumed run that fits its (fresh, unfitted) pipeline on another batch trains on differently
    /// scaled data and diverges from the run it resumes.
    /// </summary>
    private sealed class FirstFitMeanShift : IDataTransformer<float, Tensor<float>, Tensor<float>>
    {
        private float _mean;

        public bool IsFitted { get; private set; }
        public bool SupportsInverseTransform => true;
        public int[]? ColumnIndices => null;

        public void Fit(Tensor<float> data)
        {
            double sum = 0;
            for (int i = 0; i < data.Length; i++) sum += data[i];
            _mean = (float)(sum / Math.Max(1, data.Length));
            IsFitted = true;
        }

        public Tensor<float> Transform(Tensor<float> data) => Shift(data, -_mean);
        public Tensor<float> FitTransform(Tensor<float> data) { Fit(data); return Transform(data); }
        public Tensor<float> InverseTransform(Tensor<float> data) => Shift(data, _mean);
        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => inputFeatureNames ?? [];

        private static Tensor<float> Shift(Tensor<float> data, float by)
        {
            var result = new Tensor<float>(data.Shape.ToArray());
            for (int i = 0; i < data.Length; i++) result[i] = data[i] + by;
            return result;
        }
    }

    [Fact(Timeout = 180000)]
    public async Task StoppedAndResumedRun_WithFittedPreprocessing_MatchesUninterruptedRun()
    {
        await Task.Yield();
        var init = InitialWeights();
        WarmupStableDecayScheduler Wsd() => new(0.02, warmupSteps: 5, decayStartStep: 15, decaySteps: 10);
        var baselineTransform = new FirstFitMeanShift();
        var straight = await Train(25, resume: false, Checkpoints("pp-straight", saveEvery: 1000), init, Wsd(),
            featureTransform: baselineTransform);

        // Positive controls: the pipeline must actually take part in training, or the resume comparison below
        // would pass with preprocessing ignored (both runs would train on the same unprocessed data).
        Assert.True(baselineTransform.IsFitted, "the configured preprocessing was never fitted");
        var unprocessed = await Train(25, resume: false, Checkpoints("pp-none", saveEvery: 1000), init, Wsd());
        Assert.True(MaxAbsDiff(straight.Model.GetParameters(), unprocessed.Model.GetParameters()) > 1e-3,
            "preprocessing did not change the trained parameters, so the resume comparison proves nothing");

        await Train(13, resume: true, Checkpoints("pp-resumed", saveEvery: 4), init, Wsd(),
            featureTransform: new FirstFitMeanShift());
        var scrambled = new Vector<float>(Enumerable.Repeat(0.123f, init.Length).ToArray());
        var resumed = await Train(25, resume: true, Checkpoints("pp-resumed", saveEvery: 4), scrambled, Wsd(),
            featureTransform: new FirstFitMeanShift());

        Assert.True(MaxAbsDiff(resumed.Model.GetParameters(), straight.Model.GetParameters()) < 1e-6,
            "a resumed run fitted its preprocessing on a different batch than the uninterrupted run");
    }

    [Fact(Timeout = 60000)]
    public async Task StreamingTrainingOptions_OnANonStreamingBuild_AreRefused()
    {
        await Task.Yield();
        var optimizer = Optimizer(epochs: 1);
        var x = new Tensor<float>(new[] { N, InDim });
        var y = new Tensor<float>(new[] { N, 1 });
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(Model(optimizer))
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(seed: 1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1 });

        // In-memory data bypasses the streaming loop, so its options would be silently ignored: refused instead.
        Assert.Throws<NotSupportedException>(() => builder.Build(x, y));
    }

    [Fact(Timeout = 120000)]
    public async Task ResumeWithDifferentSeed_IsRefused()
    {
        await Task.Yield();
        var init = InitialWeights();
        await Train(6, resume: true, Checkpoints("seed", saveEvery: 3), init, seed: 1);
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Train(12, resume: true, Checkpoints("seed", saveEvery: 3), init, seed: 2));
    }

    [Fact(Timeout = 180000)]
    public async Task StableWsdRun_ExtendedWithConfiguredDecay_MatchesRunPlannedThatWay()
    {
        await Task.Yield();
        var init = InitialWeights();
        var planned = await Train(24, resume: false, null, init,
            new WarmupStableDecayScheduler(0.02, warmupSteps: 4, decayStartStep: 16, decaySteps: 8));

        // Stable-only run (decay never scheduled), stopped at 16 ...
        await Train(16, resume: true, Checkpoints("extend", saveEvery: 1000), init,
            new WarmupStableDecayScheduler(0.02, warmupSteps: 4, decayStartStep: int.MaxValue, decaySteps: 8));
        // ... then extended with the decay decided afterwards.
        var extended = await Train(24, resume: true, Checkpoints("extend", saveEvery: 1000), init,
            new WarmupStableDecayScheduler(0.02, warmupSteps: 4, decayStartStep: 16, decaySteps: 8),
            useConfiguredSchedulerOnResume: true);

        Assert.True(MaxAbsDiff(extended.Model.GetParameters(), planned.Model.GetParameters()) < 1e-6);
        Assert.Equal(0.0, extended.Opt.GetCurrentLearningRate(), 12);
    }

    [Fact(Timeout = 120000)]
    public async Task StepBudgetStop_AlwaysLeavesACheckpointAtTheStopStep()
    {
        await Task.Yield();
        var ckpt = Checkpoints("budget", saveEvery: 1000);
        await Train(7, resume: false, ckpt, InitialWeights());
        var latest = ckpt.LoadLatestCheckpoint();
        Assert.NotNull(latest);
        Assert.Equal(7, latest.Step);
    }

    [Fact(Timeout = 120000)]
    public async Task Validation_IsLoggedEveryNStepsAndAtTheEnd()
    {
        await Task.Yield();
        var monitor = new CapturingMonitor();
        await Train(10, resume: false, null, InitialWeights(), monitor: monitor, validation: Loader(99), validateEvery: 4);
        var history = monitor.GetMetricHistory(monitor.SessionId, "validation_loss");
        // steps 4, 8, then the final evaluation at step 10
        Assert.Equal(new[] { 4, 8, 10 }, history.Select(entry => entry.Step).ToArray());
        foreach (var (step, value, _) in history)
        {
            Assert.False(float.IsNaN(value) || float.IsInfinity(value), $"validation loss at step {step} is not finite: {value}");
            Assert.True(value >= 0f, $"validation loss at step {step} is negative: {value}");
        }
    }

    private const int Classes = 3;

    /// <summary>
    /// A 3-class classifier set: <c>[InDim]</c> features with a class-index target (a rank-0 tensor, so a batch
    /// stacks to <c>[B]</c> against <c>[B, 3]</c> logits -- PyTorch's <c>cross_entropy</c> layout), or the same
    /// classes one-hot (<c>[3]</c>, stacking to <c>[B, 3]</c>).
    /// </summary>
    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> ClassLoader(int seed, bool oneHot)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>[N];
        var y = new Tensor<float>[N];
        for (int i = 0; i < N; i++)
        {
            var xi = new Tensor<float>(new[] { InDim });
            for (int d = 0; d < InDim; d++) xi[d] = (float)(rng.NextDouble() * 2 - 1);
            int label = xi[0] + xi[1] > 0.4f ? 2 : xi[0] - xi[2] > 0f ? 1 : 0;
            x[i] = xi;
            if (oneHot)
            {
                var row = new float[Classes];
                row[label] = 1f;
                y[i] = new Tensor<float>(new[] { Classes }, new Vector<float>(row));
            }
            else
            {
                y[i] = new Tensor<float>(Array.Empty<int>(), new Vector<float>(new[] { (float)label }));
            }
        }
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            N, (i, _) => Task.FromResult((x[i], y[i])), BatchSize);
    }

    private static FeedForwardNeuralNetwork<float> Classifier(AdamOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: InDim, outputSize: Classes, layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }

    /// <summary>
    /// The logged validation loss is the training objective on the held-out batches: the loss function's tensor
    /// objective over each stacked batch, averaged over batches. It used to flatten logits and targets to vectors:
    /// class-index targets (a language model's token ids) are shorter than the logits, so validation threw, and
    /// one-hot rows read as one flat vector are scored as a single distribution over B x C logits rather than a mean
    /// of per-row cross-entropies.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Validation_ScoresTheTrainingObjective_ForClassTargets(bool oneHot)
    {
        await Task.Yield();
        var monitor = new CapturingMonitor();
        var optimizer = Optimizer(epochs: 100);
        var model = Classifier(optimizer);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(ClassLoader(1, oneHot), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 3,
                MaxSteps = 6,
                ValidationLoader = ClassLoader(99, oneHot),
                ValidateEveryNSteps = 6,
            })
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();

        var history = monitor.GetMetricHistory(monitor.SessionId, "validation_loss");
        Assert.Equal(new[] { 6 }, history.Select(entry => entry.Step).ToArray());

        // The reference: the same loss's tensor objective on the same stacked held-out batches.
        var validation = ClassLoader(99, oneHot);
        await validation.LoadAsync();
        var loss = new CrossEntropyWithLogitsLoss<float>();
        double sum = 0;
        int batches = 0;
        await foreach (var (xs, ys) in validation.GetBatchesAsync(shuffle: false))
        {
            var logits = model.Predict(Stack(xs));
            var targets = oneHot ? Stack(ys)
                : new Tensor<float>(new[] { ys.Length }, new Vector<float>(ys.Select(t => t.Data.Span[0]).ToArray()));
            sum += loss.ComputeTapeLoss(logits, targets).Data.Span[0];
            batches++;
        }
        double expected = sum / batches;
        float logged = history[0].Value;
        Assert.True(Math.Abs(logged - expected) < 1e-4 * Math.Max(1, expected),
            $"validation loss {logged} is not the training objective {expected} on the held-out batches");
        Assert.True(expected > 0 && expected < 5, $"held-out CE {expected} out of range for 3 classes");
    }

    [Fact(Timeout = 120000)]
    public async Task ConfigureLearningRateScheduler_DrivesTheOptimizer_OnTheStreamingPath()
    {
        await Task.Yield();
        var scheduler = new WarmupStableDecayScheduler(0.02, warmupSteps: 0, decayStartStep: 0, decaySteps: 10);
        var optimizer = Optimizer(epochs: 100);
        var model = Model(optimizer);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1, MaxSteps = 10 })
            .ConfigureLearningRateScheduler(scheduler)
            .BuildAsync();

        Assert.Same(scheduler, optimizer.LearningRateScheduler);
        Assert.Equal(10, scheduler.CurrentStep);
        Assert.Equal(0.0, optimizer.GetCurrentLearningRate(), 12);
    }

    /// <summary>
    /// A neural network's checkpoint JSON must not reflect over the live model: the network persists itself to the
    /// state sidecar, which is what a resume restores from. The JSON used to carry every public property of every
    /// layer (weights, caches, nested objects) -- unusable on reload, and for a 16.7M-parameter gated-DeltaNet LM it
    /// overflowed the string builder and threw OutOfMemoryException at the first save.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task NeuralNetworkCheckpointJson_LeavesTheModelToTheStateSidecar_WhichRestoresIt()
    {
        await Task.Yield();
        var dir = Path.Combine(_root, "json");
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var optimizer = Optimizer(1);
        var model = Model(optimizer);
        var weights = InitialWeights();
        model.SetParameters(weights.Clone());
        var id = manager.SaveCheckpoint(model, optimizer, 0, 3, new Dictionary<string, float> { ["loss"] = 1f });

        var jsonPath = Directory.GetFiles(dir, "checkpoint_*.json").Single();
        var json = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(jsonPath));
        Assert.Null(json.Property("Model"));
        Assert.Equal(3, (int)json["Step"]!);
        Assert.True(File.Exists(jsonPath + ".state"), "the model's state sidecar was not written");

        var restored = Model(Optimizer(1));
        Assert.True(manager.RestoreModelState(id, restored));
        Assert.Equal(0.0, MaxAbsDiff(weights, restored.GetParameters()));
    }

    /// <summary>
    /// The optimizer payload (every moment tensor) is written to a binary sidecar, not base64 inside the JSON: there it
    /// cost 4/3 of its size and one string the size of the whole payload (331 MB of JSON for a 16.7M-parameter AdamW
    /// LM), and past about a gigabyte of moments the string could not be built at all. Loading reads the bytes back
    /// unchanged, and deleting the checkpoint removes the sidecar.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task CheckpointOptimizerState_GoesToABinarySidecar_AndLoadsBackUnchanged()
    {
        await Task.Yield();
        var dir = Path.Combine(_root, "optim");
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var optimizer = Optimizer(1);
        var model = Model(optimizer);
        var id = manager.SaveCheckpoint(model, optimizer, 0, 3, new Dictionary<string, float> { ["loss"] = 1f });

        var jsonPath = Directory.GetFiles(dir, "checkpoint_*.json").Single();
        var json = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(jsonPath));
        Assert.Null(json.Property("OptimizerData"));
        Assert.True((bool)json["OptimizerDataInSidecar"]!);
        var sidecar = File.ReadAllBytes(jsonPath + ".optim");
        Assert.NotEmpty(sidecar);
        Assert.Equal(sidecar.Length, (int)json["OptimizerState"]!["SerializedStateLengthBytes"]!);

        // A fresh manager (the resume path) indexes the JSON and loads the payload from the sidecar.
        var loaded = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir).LoadCheckpoint(id);
        Assert.Equal(sidecar, loaded.OptimizerData);
        Assert.True(loaded.TryRestoreOptimizer(Optimizer(1)));

        manager.DeleteCheckpoint(id);
        Assert.False(File.Exists(jsonPath + ".optim"), "deleting the checkpoint left its optimizer sidecar");
    }

    /// <summary>A checkpoint whose optimizer sidecar is gone fails to load instead of resuming with fresh moments.</summary>
    [Fact(Timeout = 120000)]
    public async Task CheckpointWithAMissingOptimizerSidecar_FailsToLoad()
    {
        await Task.Yield();
        var dir = Path.Combine(_root, "optim-missing");
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var optimizer = Optimizer(1);
        var id = manager.SaveCheckpoint(Model(optimizer), optimizer, 0, 3, new Dictionary<string, float> { ["loss"] = 1f });
        File.Delete(Directory.GetFiles(dir, "checkpoint_*.json").Single() + ".optim");

        var ex = Assert.Throws<FileNotFoundException>(() => manager.LoadCheckpoint(id));
        Assert.Contains(".optim", ex.Message);
    }

    /// <summary>A checkpoint written before the sidecar, with the payload inline in its JSON, still loads.</summary>
    [Fact(Timeout = 120000)]
    public async Task LegacyCheckpoint_WithTheOptimizerPayloadInline_StillLoads()
    {
        await Task.Yield();
        var dir = Path.Combine(_root, "optim-legacy");
        Directory.CreateDirectory(dir);
        var optimizer = Optimizer(1);
        var legacy = new Checkpoint<float, Tensor<float>, Tensor<float>>(
            Model(optimizer), optimizer, 0, 3, new Dictionary<string, float> { ["loss"] = 1f });
        Assert.NotEmpty(legacy.OptimizerData);
        var text = Newtonsoft.Json.JsonConvert.SerializeObject(legacy);
        Assert.Contains("\"OptimizerData\"", text);
        File.WriteAllText(Path.Combine(dir, $"checkpoint_{legacy.CheckpointId}.json"), text);

        var loaded = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir).LoadCheckpoint(legacy.CheckpointId);
        Assert.Equal(legacy.OptimizerData, loaded.OptimizerData);
    }

    /// <summary>A model that does not persist itself keeps its JSON entry -- the only record the checkpoint has.</summary>
    [Fact]
    public void CheckpointJson_KeepsAModelThatHasNoStateSidecar()
    {
        var cp = new Checkpoint<float, Tensor<float>, Tensor<float>>(
            model: "plain", optimizerState: new Dictionary<string, object>(), optimizerTypeName: "SGD",
            epoch: 0, step: 1, metrics: new Dictionary<string, float>(), metadata: null);
        var json = Newtonsoft.Json.Linq.JObject.Parse(Newtonsoft.Json.JsonConvert.SerializeObject(cp));
        Assert.Equal("plain", (string)json["Model"]!);
    }

    [Fact(Timeout = 120000)]
    public async Task ReloadedCheckpoint_KeepsItsIdAndCreationTime_AcrossManagerInstances()
    {
        await Task.Yield();
        var dir = Path.Combine(_root, "ids");
        var first = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var optimizer = Optimizer(1);
        var id = first.SaveCheckpoint(Model(optimizer), optimizer, 0, 3, new Dictionary<string, float> { ["loss"] = 1f });
        var saved = first.LoadCheckpoint(id);

        var reopened = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var latest = reopened.LoadLatestCheckpoint();
        Assert.NotNull(latest);
        Assert.Equal(id, saved.CheckpointId);
        Assert.Equal(id, latest.CheckpointId);
        Assert.Equal(saved.CreatedAt, latest.CreatedAt);
    }

    [Fact]
    public void Wsd_WarmupStableDecay_Values()
    {
        var s = new WarmupStableDecayScheduler(1.0, warmupSteps: 4, decayStartStep: 10, decaySteps: 4);
        Assert.Equal(0.25, s.GetLearningRateAtStep(1), 12);
        Assert.Equal(1.0, s.GetLearningRateAtStep(4), 12);
        Assert.Equal(1.0, s.GetLearningRateAtStep(9), 12);
        Assert.Equal(0.5, s.GetLearningRateAtStep(12), 12);
        Assert.Equal(0.0, s.GetLearningRateAtStep(14), 12);
        Assert.Equal(0.0, s.GetLearningRateAtStep(100), 12);
        var sqrt = new WarmupStableDecayScheduler(1.0, 0, 0, 4, WarmupStableDecayScheduler.DecayShape.OneMinusSqrt);
        Assert.Equal(0.5, sqrt.GetLearningRateAtStep(1), 12);
    }

    private sealed class CapturingMonitor : TrainingMonitor<float>
    {
        public string SessionId { get; private set; } = string.Empty;

        public override string StartSession(string sessionName, Dictionary<string, object>? metadata = null)
        {
            SessionId = base.StartSession(sessionName, metadata);
            return SessionId;
        }
    }
}
