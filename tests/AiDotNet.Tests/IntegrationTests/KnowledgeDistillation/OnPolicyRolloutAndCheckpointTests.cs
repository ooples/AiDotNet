using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// On-policy rollouts (<see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.EnableOnPolicyRollouts"/>) and
/// checkpointing of distillation runs through the checkpoint manager: the sampler's semantics, the teacher seeing the
/// student's own sequences in both distillation loops, rollouts that reproduce across a resume, and in-memory
/// distillation auto-saving on the manager's schedule.
/// </summary>
[Collection("DiffusionGpuCuda")]
public sealed class OnPolicyRolloutAndCheckpointTests
{
    private const int SeqLen = 8;
    private const int Vocab = 32;
    private const int Width = 8;
    private const int TopK = 8;
    private const int BatchSize = 4;
    private const int Samples = 16;
    private const int Tokens = 3;

    // ---- The sampler -------------------------------------------------------------------------------------------

    private static Tensor<float> Prompts(params float[][] rows)
    {
        var flat = rows.SelectMany(r => r).ToArray();
        return new Tensor<float>(new[] { rows.Length, rows[0].Length }, new Vector<float>(flat));
    }

    // A student whose next token after t is (t + 1) mod Vocab, with overwhelming confidence.
    private static Tensor<float> CountingStudent(Tensor<float> ids)
    {
        int b = ids.Shape[0], l = ids.Shape[1];
        var logits = new Tensor<float>(new[] { b, l, Vocab });
        var flat = ids.ToArray();
        for (int r = 0; r < b; r++)
            for (int t = 0; t < l; t++)
                logits[r, t, ((int)flat[r * l + t] + 1) % Vocab] = 1000f;
        return logits;
    }

    private static Tensor<float> UniformStudent(Tensor<float> ids) => new(new[] { ids.Shape[0], ids.Shape[1], Vocab });

    [Fact]
    public void A_rollout_appends_the_students_tokens_and_keeps_the_batch_shape()
    {
        var sampler = new OnPolicyRollout<float>(interval: 1, tokens: 2, seed: 7);
        var rolled = sampler.RollOut(CountingStudent, Prompts(new[] { 5f, 6f, 7f, 8f }, new[] { 30f, 31f, 0f, 1f }));
        Assert.Equal(new[] { 2, 4 }, rolled.Shape.ToArray());
        Assert.Equal(new[] { 7f, 8f, 9f, 10f, 0f, 1f, 2f, 3f }, rolled.ToArray());

        // More tokens than the sequence holds: the whole window is generated.
        var all = new OnPolicyRollout<float>(interval: 1, tokens: 6, seed: 7).RollOut(CountingStudent, Prompts(new[] { 5f, 6f, 7f, 8f }));
        Assert.Equal(new[] { 11f, 12f, 13f, 14f }, all.ToArray());
    }

    [Fact]
    public void Rollouts_come_every_interval_batches()
    {
        var sampler = new OnPolicyRollout<float>(interval: 3, tokens: 1, seed: 1);
        var pattern = Enumerable.Range(0, 7).Select(_ => sampler.NextBatchIsRollout()).ToArray();
        Assert.Equal(new[] { false, false, true, false, false, true, false }, pattern);
    }

    [Fact]
    public void Sampling_follows_the_seed_and_the_batch_index_so_a_resume_draws_the_same_tokens()
    {
        var prompts = Prompts(new[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 9f, 9f, 9f, 9f, 9f, 9f });
        Tensor<float> After(long batches, int seed, long start = 0)
        {
            var s = new OnPolicyRollout<float>(interval: 1, tokens: 4, seed: seed, startBatch: start);
            while (s.Batches < batches) s.NextBatchIsRollout();
            return s.RollOut(UniformStudent, prompts);
        }

        var uninterrupted = After(5, seed: 3);
        Assert.Equal(uninterrupted.ToArray(), After(5, seed: 3).ToArray());
        Assert.Equal(uninterrupted.ToArray(), After(5, seed: 3, start: 3).ToArray());   // resumed at batch 3
        Assert.NotEqual(uninterrupted.ToArray(), After(6, seed: 3).ToArray());
        Assert.NotEqual(uninterrupted.ToArray(), After(5, seed: 4).ToArray());
        Assert.All(uninterrupted.ToArray().Skip(2), v => Assert.InRange(v, 0f, Vocab - 1));
    }

    [Fact]
    public void Gumbel_max_samples_follow_the_students_distribution()
    {
        // Logits ln(0.7), ln(0.2), ln(0.1) on three tokens: the sampled frequencies must match.
        var probs = new[] { 0.7, 0.2, 0.1 };
        Tensor<float> Student(Tensor<float> ids)
        {
            var logits = new Tensor<float>(new[] { ids.Shape[0], ids.Shape[1], 3 });
            for (int r = 0; r < ids.Shape[0]; r++)
                for (int t = 0; t < ids.Shape[1]; t++)
                    for (int v = 0; v < 3; v++)
                        logits[r, t, v] = (float)Math.Log(probs[v]);
            return logits;
        }

        const int rows = 4000;
        var sampler = new OnPolicyRollout<float>(interval: 1, tokens: 1, seed: 11);
        var rolled = sampler.RollOut(Student, new Tensor<float>(new[] { rows, 1 })).ToArray();
        for (int v = 0; v < 3; v++)
        {
            double freq = rolled.Count(x => x == v) / (double)rows;
            Assert.InRange(freq, probs[v] - 0.03, probs[v] + 0.03);
        }
    }

    [Fact]
    public void A_non_sequence_batch_or_student_is_rejected()
    {
        var sampler = new OnPolicyRollout<float>(interval: 1, tokens: 1, seed: 1);
        Assert.Throws<NotSupportedException>(() => sampler.RollOut(CountingStudent, new Tensor<float>(new[] { 4 })));
        Assert.Throws<NotSupportedException>(() => sampler.RollOut(x => new Tensor<float>(new[] { x.Shape[0], Vocab }), Prompts(new[] { 1f, 2f })));
    }

    [Fact]
    public void Options_validate_the_rollout_settings()
    {
        var opts = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            ValidateAfterEpoch = false,
            TeacherForward = x => x,
            EnableOnPolicyRollouts = true,
            OnPolicyRolloutInterval = 2,
            OnPolicyRolloutTokens = 4,
        };
        opts.Validate();
        opts.OnPolicyRolloutInterval = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => opts.Validate());
        opts.OnPolicyRolloutInterval = 2;
        opts.OnPolicyRolloutTokens = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => opts.Validate());
    }

    // ---- Through the facade ------------------------------------------------------------------------------------

    private static NeuralNetwork<float> BuildLm()
    {
        var emb = new EmbeddingLayer<float>(Vocab, Width);
        var layers = new List<ILayer<float>>
        {
            emb,
            new DenseLayer<float>(Width, activationFunction: new TanhActivation<float>()),
            new TiedEmbeddingHeadLayer<float>(emb),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: Width,
            outputSize: Vocab,
            layers: layers)
        {
            RandomSeed = 31,
        };
        var net = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, SeqLen }));
        var rng = RandomHelper.CreateSeededRandom(17);
        var p = net.GetParameters();
        for (int i = 0; i < p.Length; i++) p[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.3);
        net.UpdateParameters(p);
        return net;
    }

    private static float[][] Windows()
    {
        var rng = RandomHelper.CreateSeededRandom(5);
        return Enumerable.Range(0, Samples)
            .Select(_ => Enumerable.Range(0, SeqLen).Select(_ => (float)rng.Next(Vocab)).ToArray())
            .ToArray();
    }

    // A sparse teacher that records every batch it scores.
    private static (Tensor<float>, Tensor<int>) Teacher(Tensor<float> batch, List<float[]> seen)
    {
        var flat = batch.ToArray();
        seen.Add(flat);
        int b = flat.Length / SeqLen;
        var probs = new Tensor<float>(new[] { b, SeqLen, TopK });
        var ids = new Tensor<int>(new[] { b, SeqLen, TopK });
        for (int r = 0; r < b; r++)
            for (int t = 0; t < SeqLen; t++)
            {
                int start = (int)flat[r * SeqLen + t];
                for (int j = 0; j < TopK; j++)
                {
                    ids[r, t, j] = (start + j * 3) % Vocab;
                    probs[r, t, j] = 0.9f / TopK;
                }
            }
        return (probs, ids);
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Kd(List<float[]> seen) => new()
    {
        SparseTeacherForward = batch => Teacher(batch, seen),
        Strategy = new SparseTopKTailBucketDistillationStrategy<float>(TopK, temperature: 1.0, alpha: 0.5),
        SparseTopK = TopK,
        SparseTopKMinimumClasses = TopK,
        Temperature = 1.0,
        Alpha = 0.5,
        BatchSize = BatchSize,
        Epochs = 1,
        FreezeTeacher = true,
        ValidateAfterEpoch = false,
        UseEarlyStopping = false,
        EnableOnPolicyRollouts = true,
        OnPolicyRolloutInterval = 2,
        OnPolicyRolloutTokens = Tokens,
    };

    private static GpuAccelerationConfig Cpu() => new() { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu };

    // Each rolled-out row is a dataset window shifted left by Tokens, followed by Tokens generated ids.
    private static void AssertRolledOutFrom(float[] batch, IReadOnlyList<float[]> sources)
    {
        for (int r = 0; r < batch.Length / SeqLen; r++)
        {
            var row = batch.Skip(r * SeqLen).Take(SeqLen).ToArray();
            Assert.Contains(sources, w => w.Skip(Tokens).SequenceEqual(row.Take(SeqLen - Tokens)));
            Assert.All(row.Skip(SeqLen - Tokens), v => Assert.InRange(v, 0f, Vocab - 1));
        }
    }

    private static bool IsDatasetBatch(float[] batch, IReadOnlyList<float[]> windows)
        => Enumerable.Range(0, batch.Length / SeqLen)
            .All(r => windows.Any(w => w.SequenceEqual(batch.Skip(r * SeqLen).Take(SeqLen))));

    [Fact(Timeout = 120000)]
    public async Task In_memory_distillation_trains_every_second_batch_on_the_students_own_sequences()
    {
        var windows = Windows();
        var x = new Tensor<float>(new[] { Samples, SeqLen }, new Vector<float>(windows.SelectMany(w => w).ToArray()));
        var y = new Tensor<float>(new[] { Samples, SeqLen });
        var seen = new List<float[]>();
        var student = BuildLm();
        var opt = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 1 });

        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(opt)
            .ConfigureGpuAcceleration(Cpu())
            .ConfigureKnowledgeDistillation(Kd(seen))
            .BuildAsync(x, y);

        // The facade holds out part of the rows for validation, so the batches are of the rows it trains on.
        Assert.True(seen.Count >= 2, $"expected at least two distillation batches, saw {seen.Count}");
        for (int i = 0; i < seen.Count; i++)
        {
            if (i % 2 == 1)
            {
                Assert.False(IsDatasetBatch(seen[i], windows), $"batch {i} should be a rollout");
                AssertRolledOutFrom(seen[i], windows);
            }
            else
            {
                Assert.True(IsDatasetBatch(seen[i], windows), $"batch {i} should come from the dataset");
            }
        }
    }

    private static async Task<(List<float[]> Seen, Vector<float> Parameters)> StreamDistill(
        float[][] windows, int maxSteps, string? checkpointDir, bool resume, NeuralNetwork<float>? student = null, bool rollouts = true, bool eager = false)
    {
        student ??= BuildLm();
        var seen = new List<float[]>();
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: windows.Length,
            sampleReader: (i, _) => Task.FromResult((
                new Tensor<float>(new[] { SeqLen }, new Vector<float>(windows[i])),
                new Tensor<float>(new[] { SeqLen }))),
            batchSize: BatchSize,
            prefetchCount: 1,
            numWorkers: 1);
        var opt = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 100 });
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(opt)
            .ConfigureGpuAcceleration(Cpu())
            .ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 23,
                MaxSteps = maxSteps,
                ResumeFromLatestCheckpoint = resume,
            })
            .ConfigureKnowledgeDistillation(WithRollouts(Kd(seen), rollouts));
        if (eager) builder = builder.ConfigureCompilation(AiDotNet.Models.Options.CompilationOptions.Eager);
        if (checkpointDir is not null)
        {
            var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(checkpointDir);
            manager.ConfigureAutoCheckpointing(saveFrequency: 3, keepLast: 2, saveOnImprovement: false);
            builder = builder.ConfigureCheckpointManager(manager);
        }

        _ = await builder.BuildAsync();
        return (seen, student.GetParameters());
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> WithRollouts(
        KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> kd, bool on)
    {
        kd.EnableOnPolicyRollouts = on;
        return kd;
    }

    [Fact(Timeout = 180000)]
    public async Task Compiled_distillation_keeps_adam_moments_when_batches_alternate_with_and_without_labels()
    {
        // Rollout batches have no labels, dataset batches do: the compiled step re-traces at every switch. It must keep
        // the optimizer's moments, as the eager step does; dropping them restarted AdamW every other step.
        var windows = Windows();
        var eagerStudent = BuildLm();
        var compiledStudent = BuildLm();
        var (eagerSeen, eager) = await StreamDistill(windows, 6, null, false, student: eagerStudent, eager: true);
        var (compiledSeen, compiled) = await StreamDistill(windows, 6, null, false, student: compiledStudent, eager: false);
        Assert.Equal("eager_tape", eagerStudent.LastDistillationExecutionRoute);
        Assert.Equal("compiled_plan", compiledStudent.LastDistillationExecutionRoute);
        Assert.Equal(eagerSeen.Count, compiledSeen.Count);
        double maxDiff = 0;
        for (int i = 0; i < eager.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(eager[i] - compiled[i]));
        Assert.True(maxDiff < 1e-5, $"compiled and eager distillation differ by {maxDiff}");
    }

    [Fact(Timeout = 180000)]
    public async Task Streaming_distillation_rollouts_reproduce_across_a_checkpoint_resume()
    {
        var windows = Windows();
        var (uninterrupted, finalParameters) = await StreamDistill(windows, maxSteps: 6, checkpointDir: null, resume: false);
        Assert.Equal(6, uninterrupted.Count);
        for (int i = 0; i < 6; i++)
        {
            if (i % 2 == 1) AssertRolledOutFrom(uninterrupted[i], windows);
            else Assert.True(IsDatasetBatch(uninterrupted[i], windows), $"batch {i} should come from the dataset");
        }

        string dir = Path.Combine(Path.GetTempPath(), "aidotnet-kd-rollout-resume-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            // Three steps, saved by the manager at step 3; then a fresh student resumes and runs steps 4 to 6.
            var (first, _) = await StreamDistill(windows, maxSteps: 3, checkpointDir: dir, resume: false);
            Assert.NotEmpty(new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir).ListCheckpoints());
            var (second, resumedParameters) = await StreamDistill(windows, maxSteps: 6, checkpointDir: dir, resume: true);

            var stitched = first.Concat(second).ToList();
            Assert.Equal(uninterrupted.Count, stitched.Count);
            for (int i = 0; i < uninterrupted.Count; i++)
                Assert.Equal(uninterrupted[i], stitched[i]);
            for (int i = 0; i < finalParameters.Length; i++)
                Assert.Equal(finalParameters[i], resumedParameters[i], 5);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task In_memory_distillation_auto_saves_through_the_checkpoint_manager()
    {
        var windows = Windows();
        var x = new Tensor<float>(new[] { Samples, SeqLen }, new Vector<float>(windows.SelectMany(w => w).ToArray()));
        var y = new Tensor<float>(new[] { Samples, SeqLen });
        string dir = Path.Combine(Path.GetTempPath(), "aidotnet-kd-autosave-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var student = BuildLm();
            var opt = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(student,
                new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 2 });
            var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
            manager.ConfigureAutoCheckpointing(saveFrequency: 3, keepLast: 10, saveOnImprovement: false);
            var kd = Kd(new List<float[]>());
            kd.EnableOnPolicyRollouts = false;

            _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(student)
                .ConfigureOptimizer(opt)
                .ConfigureGpuAcceleration(Cpu())
                .ConfigureCheckpointManager(manager)
                .ConfigureKnowledgeDistillation(kd)
                .BuildAsync(x, y);

            // Every third optimizer step is kept (3, 6, ...), besides the build's own final save of the result.
            var steps = manager.ListCheckpoints().Select(c => c.Step).OrderBy(s => s).ToList();
            Assert.Contains(3, steps);
            Assert.Contains(6, steps);
            Assert.DoesNotContain(2, steps);
            Assert.DoesNotContain(4, steps);
            Assert.DoesNotContain(5, steps);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
