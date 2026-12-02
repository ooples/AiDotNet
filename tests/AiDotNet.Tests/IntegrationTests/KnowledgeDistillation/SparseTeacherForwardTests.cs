using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// A teacher that supplies sparse top-K targets directly (<see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.SparseTeacherForward"/>)
/// trains the student as a full-width teacher whose targets the trainer extracts itself: the same epoch losses and the
/// same weights, within rounding, on the in-memory and the streaming paths.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class SparseTeacherForwardTests
{
    private const int InputDim = 8, Classes = 40, TopK = 8, Rows = 32, Epochs = 4;
    private const double Temperature = 2.0;
    private readonly ITestOutputHelper _output;

    public SparseTeacherForwardTests(ITestOutputHelper output) => _output = output;

    private sealed class CpuEngineScope : IDisposable
    {
        private readonly IEngine _previous = AiDotNetEngine.Current;
        public CpuEngineScope() => AiDotNetEngine.Current = new CpuEngine();
        public void Dispose() => AiDotNetEngine.Current = _previous;
    }

    private static float[,] TeacherWeights()
    {
        var rng = RandomHelper.CreateSeededRandom(11);
        var w = new float[InputDim, Classes];
        for (int d = 0; d < InputDim; d++)
            for (int c = 0; c < Classes; c++)
                w[d, c] = (float)((rng.NextDouble() - 0.5) * 3.0);
        return w;
    }

    private static Tensor<float> DenseTeacher(float[,] w, Tensor<float> input)
    {
        int b = input.Shape[0];
        var z = new Tensor<float>(new[] { b, Classes });
        for (int r = 0; r < b; r++)
            for (int c = 0; c < Classes; c++)
            {
                float s = 0;
                for (int d = 0; d < InputDim; d++) s += input[r, d] * w[d, c];
                z[r, c] = s;
            }
        return z;
    }

    // An offline teacher: the top-K of softmax(logits / T) per row, computed on the host in double.
    private static (Tensor<float> TopProbabilities, Tensor<int> TopIndices) SparseTeacher(float[,] w, Tensor<float> input, int k = TopK)
    {
        var z = DenseTeacher(w, input);
        int b = z.Shape[0];
        var probs = new Tensor<float>(new[] { b, k });
        var ids = new Tensor<int>(new[] { b, k });
        for (int r = 0; r < b; r++)
        {
            double max = double.NegativeInfinity;
            for (int c = 0; c < Classes; c++) max = Math.Max(max, z[r, c] / Temperature);
            var p = new double[Classes];
            double sum = 0;
            for (int c = 0; c < Classes; c++) { p[c] = Math.Exp(z[r, c] / Temperature - max); sum += p[c]; }
            var top = Enumerable.Range(0, Classes).OrderByDescending(c => p[c]).Take(k).ToArray();
            for (int j = 0; j < k; j++)
            {
                ids[r, j] = top[j];
                probs[r, j] = (float)(p[top[j]] / sum);
            }
        }
        return (probs, ids);
    }

    private static (Tensor<float> X, Tensor<float> Y) Data()
    {
        var rng = RandomHelper.CreateSeededRandom(5);
        var x = new Tensor<float>(new[] { Rows, InputDim });
        var y = new Tensor<float>(new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++)
        {
            y[r, r % Classes] = 1.0f;
            for (int d = 0; d < InputDim; d++) x[r, d] = (float)(rng.NextDouble() - 0.5);
        }
        return (x, y);
    }

    private static NeuralNetwork<float> Student(Vector<float>? init)
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: Classes,
            layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(16, activationFunction: new SiLUActivation<float>()),
                new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
            });
        var student = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        if (init is not null) student.SetParameters(init);
        return student;
    }

    private static AdamWOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(NeuralNetwork<float>? student) =>
        new(student, new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = Epochs });

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Options(List<float> losses, int batchSize) => new()
    {
        SparseTopK = TopK,
        SparseTopKMinimumClasses = 4,
        Temperature = Temperature,
        Alpha = 0.5,
        BatchSize = batchSize,
        Epochs = Epochs,
        FreezeTeacher = true,
        ValidateAfterEpoch = false,
        UseEarlyStopping = false,
        OnEpochComplete = (_, loss) => losses.Add(loss),
    };

    // The trainer's own extraction of the dense teacher's targets (softmax(z / T), top-K), as an offline teacher that
    // cached them would hand back.
    private static (Tensor<float> TopProbabilities, Tensor<int> TopIndices) ExtractedTeacher(float[,] w, Tensor<float> input) =>
        new SparseTopKTailBucketDistillationStrategy<float>(TopK, Temperature, alpha: 0.5).ExtractTopKTargetsTensor(DenseTeacher(w, input));

    // Exact targets (the trainer's own extraction) must train bit for bit as the dense teacher. Host-computed targets
    // differ from it by float rounding of the probabilities, which Adam's normalized step can magnify on near-zero
    // gradients to a small fraction of one learning-rate step (0.02), hence the 1e-3 weight tolerance.
    private void AssertSameTraining(
        bool exactTargets, List<float> denseLosses, List<float> sparseLosses, Vector<float> dense, Vector<float> sparse)
    {
        double lossTolerance = exactTargets ? 0 : 1e-5, weightTolerance = exactTargets ? 0 : 1e-3;
        Assert.Equal(denseLosses.Count, sparseLosses.Count);
        double maxLossDiff = 0;
        for (int i = 0; i < denseLosses.Count; i++) maxLossDiff = Math.Max(maxLossDiff, Math.Abs(denseLosses[i] - sparseLosses[i]));
        for (int i = 0; i < denseLosses.Count; i++)
            Assert.True(Math.Abs(denseLosses[i] - sparseLosses[i]) <= lossTolerance * Math.Max(1.0, Math.Abs(denseLosses[i])),
                $"epoch {i}: dense-teacher loss {denseLosses[i]:R}, sparse-teacher loss {sparseLosses[i]:R}");
        Assert.Equal(dense.Length, sparse.Length);
        double maxDiff = 0;
        for (int i = 0; i < dense.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(dense[i] - sparse[i]));
        _output.WriteLine($"exactTargets={exactTargets}: max epoch-loss difference {maxLossDiff:R}, max weight difference {maxDiff:R} over {dense.Length} weights");
        Assert.True(maxDiff <= weightTolerance, $"weights differ by up to {maxDiff:R} between the dense and the sparse teacher");
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task InMemory_SparseTeacherForward_TrainsAsTheExtractedDenseTeacher(bool exactTargets)
    {
        using var _ = new CpuEngineScope();
        var (x, y) = Data();
        var w = TeacherWeights();
        var init = Student(null).GetParameters().Clone();

        var denseLosses = new List<float>();
        var denseStudent = Student(init);
        var denseKd = Options(denseLosses, batchSize: 8);
        denseKd.TeacherForward = input => DenseTeacher(w, input);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(denseStudent)
            .ConfigureOptimizer(Optimizer(denseStudent))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(denseKd)
            .BuildAsync(x, y);

        var sparseLosses = new List<float>();
        var sparseRows = new List<int>();
        var sparseStudent = Student(init);
        var sparseKd = Options(sparseLosses, batchSize: 8);
        sparseKd.SparseTeacherForward = input =>
        {
            sparseRows.Add(input.Shape[0]);
            return exactTargets ? ExtractedTeacher(w, input) : SparseTeacher(w, input);
        };
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(sparseStudent)
            .ConfigureOptimizer(Optimizer(sparseStudent))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(sparseKd)
            .BuildAsync(x, y);

        AssertSameTraining(exactTargets, denseLosses, sparseLosses, denseStudent.GetParameters(), sparseStudent.GetParameters());
        // One call per batch of at most BatchSize rows (of the training split), the same batches every epoch.
        Assert.Equal(Epochs, sparseLosses.Count);
        Assert.Equal(0, sparseRows.Count % Epochs);
        Assert.All(sparseRows, rows => Assert.InRange(rows, 1, 8));
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Streaming_SparseTeacherForward_TrainsAsTheExtractedDenseTeacher(bool exactTargets)
    {
        using var _ = new CpuEngineScope();
        var (x, y) = Data();
        var inputs = new Tensor<float>[Rows];
        var targets = new Tensor<float>[Rows];
        for (int r = 0; r < Rows; r++)
        {
            inputs[r] = new Tensor<float>(new[] { InputDim });
            targets[r] = new Tensor<float>(new[] { Classes });
            for (int d = 0; d < InputDim; d++) inputs[r][d] = x[r, d];
            for (int c = 0; c < Classes; c++) targets[r][c] = y[r, c];
        }
        StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader() => new(
            sampleCount: Rows,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: 8,
            prefetchCount: 1,
            numWorkers: 1);
        var w = TeacherWeights();
        var init = Student(null).GetParameters().Clone();

        var denseStudent = Student(init);
        var denseKd = Options(new List<float>(), batchSize: 4);
        denseKd.TeacherForward = input => DenseTeacher(w, input);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(denseStudent)
            .ConfigureOptimizer(Optimizer(null))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(denseKd)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 17, MaxSteps = 8 })
            .BuildAsync();

        var sparseRows = new List<int>();
        var sparseStudent = Student(init);
        var sparseKd = Options(new List<float>(), batchSize: 4);
        sparseKd.SparseTeacherForward = input =>
        {
            sparseRows.Add(input.Shape[0]);
            return exactTargets ? ExtractedTeacher(w, input) : SparseTeacher(w, input);
        };
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(sparseStudent)
            .ConfigureOptimizer(Optimizer(null))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(sparseKd)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 17, MaxSteps = 8 })
            .BuildAsync();

        // The loader's batches of 8 train as sub-batches of the distillation BatchSize (4).
        Assert.NotEmpty(sparseRows);
        Assert.All(sparseRows, rows => Assert.Equal(4, rows));
        AssertSameTraining(exactTargets, new List<float>(), new List<float>(), denseStudent.GetParameters(), sparseStudent.GetParameters());
    }

    [Fact(Timeout = 60000)]
    public async Task SparseTeacherForward_WithAnotherTeacher_IsRefused()
    {
        using var _ = new CpuEngineScope();
        var (x, y) = Data();
        var w = TeacherWeights();
        var kd = Options(new List<float>(), batchSize: 8);
        kd.TeacherForward = input => DenseTeacher(w, input);
        kd.SparseTeacherForward = input => SparseTeacher(w, input);

        var validate = Assert.Throws<ArgumentException>(() => kd.Validate());
        Assert.Contains("SparseTeacherForward", validate.Message, StringComparison.Ordinal);

        var student = Student(null);
        var build = await Assert.ThrowsAnyAsync<Exception>(() => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer(student))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd)
            .BuildAsync(x, y));
        Assert.Contains("SparseTeacherForward", Flatten(build), StringComparison.Ordinal);
    }

    [Theory(Timeout = 60000)]
    [InlineData("k-past-classes")]
    [InlineData("rows")]
    [InlineData("ids-shape")]
    public async Task SparseTeacherForward_WithMismatchedTargets_IsRefused(string mismatch)
    {
        using var _ = new CpuEngineScope();
        var (x, y) = Data();
        var w = TeacherWeights();
        var kd = Options(new List<float>(), batchSize: 8);
        kd.SparseTeacherForward = input => mismatch switch
        {
            "k-past-classes" => (new Tensor<float>(new[] { input.Shape[0], Classes + 1 }), new Tensor<int>(new[] { input.Shape[0], Classes + 1 })),
            "rows" => SparseTeacher(w, SliceRows(input, input.Shape[0] - 1)),
            _ => (SparseTeacher(w, input).TopProbabilities, new Tensor<int>(new[] { input.Shape[0], TopK - 1 })),
        };

        var student = Student(null);
        var build = await Assert.ThrowsAnyAsync<Exception>(() => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer(student))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd)
            .BuildAsync(x, y));
        Assert.Contains("SparseTeacherForward", Flatten(build), StringComparison.Ordinal);
    }

    // Counts reshapes of [B, 1, K] float tensors (the teacher probabilities below; nothing else in these runs has that
    // shape), and those of them recorded on a gradient tape.
    private sealed class TeacherTargetProbeEngine : CpuEngine
    {
        public int TargetReshapes;
        public int RecordedTargetReshapes;

        public override Tensor<T> Reshape<T>(Tensor<T> tensor, int[] newShape)
        {
            if (typeof(T) == typeof(float) && tensor.Rank == 3 && tensor.Shape[1] == 1 && tensor.Shape[2] == SparseTeacherForwardTests.TopK)
            {
                TargetReshapes++;
                if (DifferentiableOps.IsRecording<T>() && !NoGradScope<T>.IsSuppressed) RecordedTargetReshapes++;
            }
            return base.Reshape(tensor, newShape);
        }
    }

    // [B, 1, K] / [B, 1, Classes]: a sequence-shaped teacher output over a [B, Classes] student, so the loss has to bring
    // the targets to [rows, K] itself.
    private static Tensor<T> WithUnitSequenceAxis<T>(Tensor<T> t) => t.Reshape(new[] { t.Shape[0], 1, t.Shape[1] });

    /// <summary>
    /// Pre-extracted sparse targets are constants: with a small student (a short tape), neither SparseTeacherForward's
    /// targets nor a frozen teacher's extracted ones may reach the loss through a view recorded on the student's tape.
    /// Such a view made the backward treat them as needing a gradient, and run its dense teacher-probability path.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("sparse-forward", false)]
    [InlineData("sparse-forward", true)]
    [InlineData("frozen-teacher", false)]
    [InlineData("frozen-teacher", true)]
    public async Task PreExtractedSparseTargets_ReachTheLossAsConstants(string source, bool streaming)
    {
        var previous = AiDotNetEngine.Current;
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        var probe = new TeacherTargetProbeEngine();
        try
        {
            // The opt-out resets any non-CpuEngine to the CPU engine; a caller-assigned engine is kept without it.
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            AiDotNetEngine.Current = probe;
            var (x, y) = Data();
            var w = TeacherWeights();
            var student = Student(null);
            var kd = Options(new List<float>(), batchSize: 8);
            if (source == "sparse-forward")
            {
                kd.SparseTeacherForward = input =>
                {
                    var (p, ids) = SparseTeacher(w, input);
                    return (WithUnitSequenceAxis(p), WithUnitSequenceAxis(ids));
                };
            }
            else
            {
                kd.TeacherForward = input => WithUnitSequenceAxis(DenseTeacher(w, input));
            }

            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(student)
                .ConfigureCompilation(CompilationOptions.Eager)
                .ConfigureKnowledgeDistillation(kd);
            if (streaming)
            {
                var inputs = new Tensor<float>[Rows];
                var targets = new Tensor<float>[Rows];
                for (int r = 0; r < Rows; r++)
                {
                    inputs[r] = new Tensor<float>(new[] { InputDim });
                    targets[r] = new Tensor<float>(new[] { Classes });
                    for (int d = 0; d < InputDim; d++) inputs[r][d] = x[r, d];
                    for (int c = 0; c < Classes; c++) targets[r][c] = y[r, c];
                }
                await builder
                    .ConfigureOptimizer(Optimizer(null))
                    .ConfigureDataLoader(
                        new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                            sampleCount: Rows, sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
                            batchSize: 8, prefetchCount: 1, numWorkers: 1),
                        new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 17, MaxSteps = 4 })
                    .BuildAsync();
            }
            else
            {
                await builder.ConfigureOptimizer(Optimizer(student)).BuildAsync(x, y);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }

        Assert.True(probe.TargetReshapes > 0, "the teacher probabilities were never brought to [rows, K]");
        Assert.True(probe.RecordedTargetReshapes == 0,
            $"{probe.RecordedTargetReshapes} of {probe.TargetReshapes} reshapes of the teacher probabilities were recorded on the student's tape");
    }

    private static Tensor<float> SliceRows(Tensor<float> input, int rows)
    {
        var slice = new Tensor<float>(new[] { rows, InputDim });
        for (int r = 0; r < rows; r++)
            for (int d = 0; d < InputDim; d++) slice[r, d] = input[r, d];
        return slice;
    }

    private static string Flatten(Exception error)
    {
        var messages = new List<string>();
        for (Exception? e = error; e is not null; e = e.InnerException) messages.Add(e.Message);
        return string.Join(" | ", messages);
    }
}
