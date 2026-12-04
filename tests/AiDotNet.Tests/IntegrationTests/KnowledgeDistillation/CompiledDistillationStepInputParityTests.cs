using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Compiled vs eager knowledge distillation through the public facade (<c>ConfigureKnowledgeDistillation</c> with
/// <c>SparseTeacherForward</c>): six batches whose inputs, teacher top-K targets and labels all differ must train the
/// same student whether the distillation step runs as a compiled training plan or on the eager tape. The compiled plan
/// is traced on the first batch and replayed afterwards, so every per-step input (teacher probabilities, teacher class
/// ids, labels) has to be rebound on each replay; a stale one shows up as a parameter or loss gap from the second step.
/// </summary>
/// <remarks>
/// <para>Two shapes: a flat classifier through the in-memory <c>BuildAsync(x, y)</c> pipeline, and a small tied-head
/// language model through the streaming <c>ConfigureDataLoader</c> pipeline with rank-3 <c>[B, S, K]</c> teacher targets
/// (flattened per step by the facade), K = 64 and float token-id labels (converted to int32 class indices per step).</para>
/// <para>Each run records the engine current during its teacher calls and asserts it, so a "CPU" case cannot silently
/// run on the GPU engine or the reverse. The engine is process-global, so this class joins the serialized GPU
/// collection.</para>
/// </remarks>
[Collection("DiffusionGpuCuda")]
public sealed class CompiledDistillationStepInputParityTests
{
    private const int Rows = 24;
    private const int InputDim = 12;
    private const int HiddenDim = 16;
    private const int Classes = 32;
    private const int TopK = 8;
    private const int BatchSize = 4;

    private readonly ITestOutputHelper _output;

    public CompiledDistillationStepInputParityTests(ITestOutputHelper output) => _output = output;

    private static NeuralNetwork<float> BuildStudent(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(HiddenDim, activationFunction: new TanhActivation<float>()),
            new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: Classes,
            layers: layers);
        var net = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, InputDim }));
        var p = net.GetParameters();
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.12);
        }
        net.UpdateParameters(p);
        return net;
    }

    /// <summary>
    /// Per-row teacher targets. The row index is carried in the last input feature, so the sparse teacher reads its
    /// targets from the batch it is given, as a real teacher would.
    /// </summary>
    private static (float[][] Probs, int[][] Ids) TeacherTable(string teacherMode)
    {
        var probs = new float[Rows][];
        var ids = new int[Rows][];
        for (int r = 0; r < Rows; r++)
        {
            int idRow = teacherMode == "fixed-ids" ? 0 : r;
            int probRow = teacherMode == "fixed-probs" ? 0 : r;
            ids[r] = new int[TopK];
            for (int j = 0; j < TopK; j++)
            {
                ids[r][j] = (idRow * 5 + j * 3) % Classes;   // distinct within a row: 3 and 32 are coprime
            }
            var raw = new double[TopK];
            double sum = 0;
            var rowRng = RandomHelper.CreateSeededRandom(1000 + probRow);
            for (int j = 0; j < TopK; j++)
            {
                raw[j] = 0.05 + rowRng.NextDouble();
                sum += raw[j];
            }
            probs[r] = new float[TopK];
            for (int j = 0; j < TopK; j++)
            {
                probs[r][j] = (float)(raw[j] / sum * 0.9);   // tail mass 0.1
            }
        }
        return (probs, ids);
    }

    private static (Tensor<float> X, Tensor<float> Y) Dataset(string labelMode)
    {
        var rng = RandomHelper.CreateSeededRandom(41);
        var x = new Tensor<float>(new[] { Rows, InputDim });
        var y = labelMode == "indices" ? new Tensor<float>(new[] { Rows }) : new Tensor<float>(new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++)
        {
            int cls = (r * 7 + 3) % Classes;
            if (labelMode == "indices")
            {
                y[r] = cls;
            }
            else
            {
                y[r, cls] = 1.0f;
            }
            for (int c = 0; c < InputDim - 1; c++)
            {
                x[r, c] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.75);
            }
            x[r, InputDim - 1] = r * 0.05f;
        }
        return (x, y);
    }

    private static GpuAccelerationConfig CpuOnlyConfig() => new GpuAccelerationConfig
    {
        DeviceType = GpuDeviceType.CPU,
        UsageLevel = GpuUsageLevel.AlwaysCpu,
    };

    private static async Task<(NeuralNetwork<float> Student, float EpochLoss)> Train(
        bool compiled, bool gpu, List<string> engines, string labelMode, string teacherMode, double alpha)
    {
        var student = BuildStudent(seed: 29);
        var (x, y) = Dataset(labelMode);
        var (probs, ids) = TeacherTable(teacherMode);
        float epochLoss = float.NaN;

        var adamw = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.02,
                WeightDecay = 0.01,
                MaxIterations = 1,
            });

        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            SparseTeacherForward = batch =>
            {
                engines.Add(AiDotNetEngine.Current.GetType().Name);
                var flat = batch.ToArray();
                int n = batch.Shape[0];
                var p = new Tensor<float>(new[] { n, TopK });
                var i = new Tensor<int>(new[] { n, TopK });
                for (int b = 0; b < n; b++)
                {
                    int r = (int)Math.Round(flat[b * InputDim + InputDim - 1] / 0.05f);
                    for (int j = 0; j < TopK; j++)
                    {
                        p[b, j] = probs[r][j];
                        i[b, j] = ids[r][j];
                    }
                }
                return (p, i);
            },
            SparseTopK = TopK,
            SparseTopKMinimumClasses = 16,
            Temperature = 1.0,
            Alpha = alpha,
            BatchSize = BatchSize,
            Epochs = 1,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
            OnEpochComplete = (_, loss) => epochLoss = loss,
        };
        kd.Validate();

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(adamw);
        if (!gpu)
        {
            builder = builder.ConfigureGpuAcceleration(CpuOnlyConfig());
        }
        if (!compiled)
        {
            builder = builder.ConfigureCompilation(CompilationOptions.Eager);
        }
        _ = await builder.ConfigureKnowledgeDistillation(kd).BuildAsync(x, y);
        return (student, epochLoss);
    }

    private static void AssertEngine(List<string> engines, bool gpu, string run)
    {
        string expected = gpu ? nameof(DirectGpuTensorEngine) : nameof(CpuEngine);
        Assert.NotEmpty(engines);
        foreach (var e in engines)
        {
            Assert.True(e == expected, $"{run}: the teacher ran under {e}, expected {expected}");
        }
    }

    private void AssertSameTraining(string name, NeuralNetwork<float> compiledStudent, NeuralNetwork<float> eagerStudent,
        double compiledLoss, double eagerLoss, int steps)
    {
        // A silent eager fallback would match trivially, so the compiled run must have replayed a compiled plan.
        Assert.Equal("compiled_plan", compiledStudent.LastDistillationExecutionRoute);
        Assert.Equal("eager_tape", eagerStudent.LastDistillationExecutionRoute);

        var a = compiledStudent.GetParameters();
        var b = eagerStudent.GetParameters();
        Assert.Equal(b.Length, a.Length);
        float maxDiff = 0f;
        int worst = -1;
        for (int i = 0; i < a.Length; i++)
        {
            float d = Math.Abs(a[i] - b[i]);
            if (d > maxDiff || float.IsNaN(d))
            {
                maxDiff = float.IsNaN(d) ? float.NaN : d;
                worst = i;
                if (float.IsNaN(d)) break;
            }
        }
        double lossRel = double.IsNaN(compiledLoss) && double.IsNaN(eagerLoss)
            ? 0.0
            : Math.Abs(compiledLoss - eagerLoss) / Math.Max(1e-12, Math.Abs(eagerLoss));
        _output.WriteLine(
            $"{name}: loss compiled {compiledLoss:R} eager {eagerLoss:R} (rel {lossRel:E3}); " +
            $"parameter max abs diff {maxDiff:E3} at {worst} of {a.Length}");

        Assert.True(lossRel <= 1e-5,
            $"{name}: compiled vs eager loss differ: compiled {compiledLoss:R}, eager {eagerLoss:R}, rel {lossRel:E3}");
        Assert.True(maxDiff <= 1e-5f,
            $"{name}: compiled vs eager parameters differ after {steps} distillation steps: max abs diff {maxDiff:E3} at {worst}");
    }

    private async Task AssertCompiledMatchesEager(bool gpu, string labelMode, string teacherMode, double alpha)
    {
        var compiledEngines = new List<string>();
        var eagerEngines = new List<string>();
        var (compiledStudent, compiledLoss) = await Train(compiled: true, gpu, compiledEngines, labelMode, teacherMode, alpha);
        var (eagerStudent, eagerLoss) = await Train(compiled: false, gpu, eagerEngines, labelMode, teacherMode, alpha);
        AssertEngine(compiledEngines, gpu, "compiled");
        AssertEngine(eagerEngines, gpu, "eager");
        AssertSameTraining($"flat {(gpu ? "gpu" : "cpu")} labels={labelMode} teacher={teacherMode} alpha={alpha}",
            compiledStudent, eagerStudent, compiledLoss, eagerLoss, Rows / BatchSize);
    }

    private static async Task RunOn(IEngine engine, Func<Task> body)
    {
        var previous = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = engine;
            await body();
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    // ---- Sequence shape: tied-head language model, streaming pipeline, rank-3 sparse teacher targets ----

    private const int SeqLen = 16;
    private const int SeqVocab = 512;
    private const int SeqWidth = 32;
    private const int SeqTopK = 64;
    private const int SeqSamples = 24;
    private const int SeqSteps = SeqSamples / BatchSize;

    private static NeuralNetwork<float> BuildTiedLm()
    {
        var emb = new EmbeddingLayer<float>(SeqVocab, SeqWidth);
        var layers = new List<ILayer<float>>
        {
            emb,
            new DenseLayer<float>(SeqWidth, activationFunction: new TanhActivation<float>()),
            new DenseLayer<float>(SeqWidth, activationFunction: new TanhActivation<float>()),
            new RMSNormalizationLayer<float>(SeqWidth),
            new TiedEmbeddingHeadLayer<float>(emb),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: SeqWidth,
            outputSize: SeqVocab,
            layers: layers)
        {
            RandomSeed = 703,
        };
        var net = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, SeqLen }));
        var rng = RandomHelper.CreateSeededRandom(91);
        var p = net.GetParameters();
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.1);
        }
        net.UpdateParameters(p);
        return net;
    }

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) TokenWindows()
    {
        var rng = RandomHelper.CreateSeededRandom(5);
        var inputs = new Tensor<float>[SeqSamples];
        var targets = new Tensor<float>[SeqSamples];
        for (int n = 0; n < SeqSamples; n++)
        {
            var x = new float[SeqLen];
            var y = new float[SeqLen];
            for (int t = 0; t < SeqLen; t++)
            {
                x[t] = rng.Next(SeqVocab);
            }
            for (int t = 0; t < SeqLen; t++)
            {
                y[t] = t + 1 < SeqLen ? x[t + 1] : rng.Next(SeqVocab);   // next-token labels, as float ids
            }
            inputs[n] = new Tensor<float>(new[] { SeqLen }, new Vector<float>(x));
            targets[n] = new Tensor<float>(new[] { SeqLen }, new Vector<float>(y));
        }
        return (inputs, targets);
    }

    /// <summary>
    /// A deterministic sparse teacher over token windows [B, S]: for each position, K distinct class ids and
    /// probabilities summing to 0.9 (tail 0.1), both derived from the window's tokens up to that position.
    /// </summary>
    private static (Tensor<float> TopProbabilities, Tensor<int> TopIndices) SequenceTeacher(Tensor<float> batch, List<string> engines)
    {
        engines.Add(AiDotNetEngine.Current.GetType().Name);
        var flat = batch.ToArray();
        int b = flat.Length / SeqLen;
        var probs = new Tensor<float>(new[] { b, SeqLen, SeqTopK });
        var ids = new Tensor<int>(new[] { b, SeqLen, SeqTopK });
        for (int r = 0; r < b; r++)
        {
            int h = 17;
            for (int t = 0; t < SeqLen; t++)
            {
                h = unchecked(h * 31 + (int)flat[r * SeqLen + t] + 7 * t) & 0x7fffffff;
                var rowRng = RandomHelper.CreateSeededRandom(h);
                var raw = new double[SeqTopK];
                double sum = 0;
                for (int j = 0; j < SeqTopK; j++)
                {
                    raw[j] = 0.05 + rowRng.NextDouble();
                    sum += raw[j];
                }
                int start = h % SeqVocab;
                for (int j = 0; j < SeqTopK; j++)
                {
                    ids[r, t, j] = (start + j * 7) % SeqVocab;   // distinct: 7 is coprime with 512 and K < 512
                    probs[r, t, j] = (float)(raw[j] / sum * 0.9);
                }
            }
        }
        return (probs, ids);
    }

    private static async Task<NeuralNetwork<float>> TrainSequence(bool compiled, bool gpu, List<string> engines, double alpha)
    {
        var student = BuildTiedLm();
        var (inputs, targets) = TokenWindows();
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: inputs.Length,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: BatchSize,
            prefetchCount: 1,
            numWorkers: 1);
        var adamw = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                WeightDecay = 0.01,
                MaxIterations = SeqSteps,
            });
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            SparseTeacherForward = batch => SequenceTeacher(batch, engines),
            Strategy = new SparseTopKTailBucketDistillationStrategy<float>(SeqTopK, temperature: 1.0, alpha: alpha),
            SparseTopK = SeqTopK,
            SparseTopKMinimumClasses = SeqTopK,
            Temperature = 1.0,
            Alpha = alpha,
            BatchSize = BatchSize,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
        };
        kd.Validate();

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(adamw)
            .ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 17,
                MaxSteps = SeqSteps,
            });
        if (!gpu)
        {
            builder = builder.ConfigureGpuAcceleration(CpuOnlyConfig());
        }
        if (!compiled)
        {
            builder = builder.ConfigureCompilation(CompilationOptions.Eager);
        }
        _ = await builder.ConfigureKnowledgeDistillation(kd).BuildAsync();
        return student;
    }

    private async Task AssertSequenceCompiledMatchesEager(bool gpu, double alpha)
    {
        var compiledEngines = new List<string>();
        var eagerEngines = new List<string>();
        var compiledStudent = await TrainSequence(compiled: true, gpu, compiledEngines, alpha);
        var eagerStudent = await TrainSequence(compiled: false, gpu, eagerEngines, alpha);
        AssertEngine(compiledEngines, gpu, "compiled");
        AssertEngine(eagerEngines, gpu, "eager");
        Assert.Equal(SeqSteps, compiledEngines.Count);
        AssertSameTraining($"sequence {(gpu ? "gpu" : "cpu")} alpha={alpha}", compiledStudent, eagerStudent,
            double.NaN, double.NaN, SeqSteps);
    }

    private static DirectGpuTensorEngine? TryGpu()
    {
        try
        {
            var gpu = new DirectGpuTensorEngine();
            if (gpu.SupportsGpu && gpu.IsGpuAvailable)
            {
                return gpu;
            }
            gpu.Dispose();
        }
        catch
        {
            // no GPU backend on this host
        }
        return null;
    }

    private static async Task OnGpu(Func<Task> body)
    {
        var gpu = TryGpu();
        // The test assembly sets the AIDOTNET_DISABLE_GPU opt-out at load, and BuildAsync's default path then resets any
        // engine to the CPU engine; the GPU cases lift it for their run (the engine assertions check it took effect).
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            Skip.If(gpu is null, "No GPU engine available on this host; compiled-vs-eager GPU distillation parity cannot be measured.");
            await RunOn(gpu ?? throw new InvalidOperationException("unreachable: skipped above"), body);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            gpu?.Dispose();
        }
    }

    [Theory]
    [InlineData("onehot", "vary", 0.4)]
    [InlineData("indices", "vary", 0.4)]
    [InlineData("onehot", "vary", 1.0)]
    [InlineData("onehot", "fixed-ids", 0.4)]
    [InlineData("onehot", "fixed-probs", 0.4)]
    public Task Cpu_compiled_distillation_matches_eager_over_six_steps(string labelMode, string teacherMode, double alpha)
        => RunOn(new CpuEngine(), () => AssertCompiledMatchesEager(gpu: false, labelMode, teacherMode, alpha));

    [SkippableTheory]
    [Trait("Category", "GPU")]
    [InlineData("onehot", "vary", 0.4)]
    [InlineData("indices", "vary", 0.4)]
    [InlineData("onehot", "vary", 1.0)]
    [InlineData("onehot", "fixed-ids", 0.4)]
    [InlineData("onehot", "fixed-probs", 0.4)]
    public Task Gpu_compiled_distillation_matches_eager_over_six_steps(string labelMode, string teacherMode, double alpha)
        => OnGpu(() => AssertCompiledMatchesEager(gpu: true, labelMode, teacherMode, alpha));

    [Theory]
    [InlineData(0.5)]
    [InlineData(1.0)]
    public Task Cpu_streaming_sequence_distillation_compiled_matches_eager_over_six_steps(double alpha)
        => RunOn(new CpuEngine(), () => AssertSequenceCompiledMatchesEager(gpu: false, alpha));

    [SkippableTheory]
    [Trait("Category", "GPU")]
    [InlineData(0.5)]
    [InlineData(1.0)]
    public Task Gpu_streaming_sequence_distillation_compiled_matches_eager_over_six_steps(double alpha)
        => OnGpu(() => AssertSequenceCompiledMatchesEager(gpu: true, alpha));
}
