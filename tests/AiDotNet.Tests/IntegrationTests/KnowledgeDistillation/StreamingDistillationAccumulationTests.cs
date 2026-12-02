using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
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

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Streaming knowledge distillation with gradient accumulation takes one optimizer step per
/// <c>GradientAccumulationSteps</c> loader batches, over their token-weighted mean gradient, as one batch that many
/// times larger would: N x b trains as 1 x (N b) in step count and weights, for a full-width teacher and for sparse
/// targets supplied by the teacher. Data-parallel ranks distilling their shards of a global batch train as one process
/// on the whole batch. (Before, the distillation step ignored accumulation and the distributed coordinator: every loader
/// batch took its own step, and each rank stepped on its own gradients.)
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class StreamingDistillationAccumulationTests
{
    private const int InputDim = 8, Classes = 40, TopK = 8, Rows = 32;
    private const double Temperature = 2.0;

    private sealed class CpuEngineScope : IDisposable
    {
        private readonly IEngine _previous = AiDotNetEngine.Current;
        public CpuEngineScope() => AiDotNetEngine.Current = new CpuEngine();
        public void Dispose() => AiDotNetEngine.Current = _previous;
    }

    // Counts the optimizer steps the network actually completed.
    private sealed class CountingStudent : NeuralNetwork<float>
    {
        public CountingStudent(NeuralNetworkArchitecture<float> arch) : base(arch, lossFunction: new CrossEntropyLoss<float>()) { }
        public int Steps { get; private set; }
        protected override void OnOptimizerStepEnded(bool succeeded)
        {
            base.OnOptimizerStepEnded(succeeded);
            if (succeeded) Steps++;
        }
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

    private static (Tensor<float> TopProbabilities, Tensor<int> TopIndices) SparseTeacher(float[,] w, Tensor<float> input) =>
        new SparseTopKTailBucketDistillationStrategy<float>(TopK, Temperature, alpha: 0.5).ExtractTopKTargetsTensor(DenseTeacher(w, input));

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) Samples()
    {
        var rng = RandomHelper.CreateSeededRandom(5);
        var inputs = new Tensor<float>[Rows];
        var targets = new Tensor<float>[Rows];
        for (int r = 0; r < Rows; r++)
        {
            inputs[r] = new Tensor<float>(new[] { InputDim });
            targets[r] = new Tensor<float>(new[] { Classes });
            targets[r][r % Classes] = 1.0f;
            for (int d = 0; d < InputDim; d++) inputs[r][d] = (float)(rng.NextDouble() - 0.5);
        }
        return (inputs, targets);
    }

    private static CountingStudent Student(Vector<float>? init)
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
        var student = new CountingStudent(arch);
        if (init is not null) student.SetParameters(init);
        return student;
    }

    private static Vector<float> InitialWeights()
    {
        var probe = Student(null);
        return probe.GetParameters().Clone();
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Options(int batchSize, bool sparse, float[,] w)
    {
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            SparseTopK = TopK,
            SparseTopKMinimumClasses = 4,
            Temperature = Temperature,
            Alpha = 0.5,
            BatchSize = batchSize,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
        };
        if (sparse) kd.SparseTeacherForward = input => SparseTeacher(w, input);
        else kd.TeacherForward = input => DenseTeacher(w, input);
        return kd;
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader(Tensor<float>[] inputs, Tensor<float>[] targets, int batchSize) => new(
        sampleCount: inputs.Length,
        sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
        batchSize: batchSize,
        prefetchCount: 1,
        numWorkers: 1);

    private static AdamWOptimizer<float, Tensor<float>, Tensor<float>> Optimizer() =>
        new(null, new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = 100 });

    private static async Task<(Vector<float> Weights, int Steps)> Distill(
        int loaderBatch, int accumulation, long maxSteps, bool sparse, Vector<float> init,
        int? distillationBatch = null, ITrainingMonitor<float>? monitor = null)
    {
        var (inputs, targets) = Samples();
        var w = TeacherWeights();
        var student = Student(init.Clone());
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer())
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(Options(distillationBatch ?? loaderBatch, sparse, w))
            .ConfigureDataLoader(Loader(inputs, targets, loaderBatch), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 17,
                MaxSteps = maxSteps,
                GradientAccumulationSteps = accumulation,
                MonitorEveryNSteps = 2,
            });
        if (monitor is not null) builder = builder.ConfigureTrainingMonitor(monitor);
        await builder.BuildAsync();
        return (student.GetParameters(), student.Steps);
    }

    private static double MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Streaming_Distillation_Accumulation_TrainsAsOneLargerBatch(bool sparseTeacher)
    {
        using var _ = new CpuEngineScope();
        var init = InitialWeights();

        var accumulated = await Distill(loaderBatch: 8, accumulation: 2, maxSteps: 2, sparseTeacher, init);
        var oneBatch = await Distill(loaderBatch: 16, accumulation: 1, maxSteps: 2, sparseTeacher, init);

        Assert.Equal(2, oneBatch.Steps);
        Assert.Equal(oneBatch.Steps, accumulated.Steps);
        double diff = MaxAbsDiff(accumulated.Weights, oneBatch.Weights);
        // fp32 summation order differs between 2 x 8 and 1 x 16; AdamW's early steps (about lr * sign(g)) can magnify it.
        Assert.True(diff <= 1e-4, $"2 x 8 accumulated distillation differs from 1 x 16 by {diff:R}");
    }

    /// <summary>
    /// Without accumulation a loader batch larger than the distillation batch trains as several sub-batches, each its
    /// own optimizer step. The step budget, the reported steps and the learning-rate schedule (the optimizer's, ticked
    /// once per step) all count those optimizer steps, not loader batches: a 6-step budget over 16-row loader batches
    /// split into 4-row sub-batches stops after 6 updates, and the last reported step is the 6th.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Streaming_Distillation_SubBatchSteps_CountTowardTheBudgetAndTheReportedSteps(bool sparseTeacher)
    {
        using var _ = new CpuEngineScope();
        var monitor = new AiDotNet.Tests.IntegrationTests.Training.StreamingStepMonitorTests.RecordingMonitor();

        var run = await Distill(loaderBatch: 16, accumulation: 1, maxSteps: 6, sparseTeacher, InitialWeights(),
            distillationBatch: 4, monitor: monitor);

        Assert.Equal(6, run.Steps);
        Assert.NotEmpty(monitor.Progress);
        Assert.Equal(6, monitor.Progress[monitor.Progress.Count - 1].Step);
        Assert.All(monitor.Progress, p => Assert.True(p.Step <= 6, $"reported step {p.Step} is past the 6-step budget"));
    }

    /// <summary>
    /// A step budget that ends inside a loader batch stops after that sub-batch: 16-row loader batches in 4-row
    /// distillation sub-batches with a 6-step budget (the 2nd sub-batch of the 2nd loader batch) train bit for bit as
    /// 4-row loader batches, one sub-batch each, over the same 6 steps.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Streaming_Distillation_BudgetEndingInsideALoaderBatch_TrainsAsSteppingThoseSubBatches(bool sparseTeacher)
    {
        using var _ = new CpuEngineScope();
        var init = InitialWeights();

        var split = await Distill(loaderBatch: 16, accumulation: 1, maxSteps: 6, sparseTeacher, init, distillationBatch: 4);
        var oneEach = await Distill(loaderBatch: 4, accumulation: 1, maxSteps: 6, sparseTeacher, init, distillationBatch: 4);

        Assert.Equal(6, split.Steps);
        Assert.Equal(6, oneEach.Steps);
        Assert.Equal(0.0, MaxAbsDiff(split.Weights, oneEach.Weights));
    }

    [Theory(Timeout = 180000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Streaming_Distillation_TwoDataParallelRanks_TrainAsOneProcessOnTheGlobalBatch(bool sparseTeacher)
    {
        using var _ = new CpuEngineScope();
        var init = InitialWeights();
        var oneProcess = await Distill(loaderBatch: 16, accumulation: 1, maxSteps: 2, sparseTeacher, init);

        var (inputs, targets) = Samples();
        var w = TeacherWeights();
        string session = "kd_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2)
            .Select(r => (ICommunicationBackend<float>)new InMemoryCommunicationBackend<float>(r, 2, session))
            .ToArray();
        try
        {
            var ranks = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                using var engine = new CpuEngineScope();
                var student = Student(init.Clone());
                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(student)
                    .ConfigureOptimizer(Optimizer())
                    .ConfigureCompilation(CompilationOptions.Eager)
                    .ConfigureKnowledgeDistillation(Options(8, sparseTeacher, w))
                    .ConfigureDataLoader(Loader(inputs, targets, 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 17,
                        MaxSteps = 2,
                    })
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
                return (Weights: student.GetParameters(), student.Steps);
            })));

            double rankDiff = MaxAbsDiff(ranks[0].Weights, ranks[1].Weights);
            Assert.True(rankDiff == 0, $"the two ranks ended with different weights (max diff {rankDiff:R})");
            Assert.Equal(oneProcess.Steps, ranks[0].Steps);
            double diff = MaxAbsDiff(ranks[0].Weights, oneProcess.Weights);
            Assert.True(diff <= 1e-4, $"2 ranks x 8 differ from one process x 16 by {diff:R}");
        }
        finally
        {
            foreach (var b in backends)
            {
                try { if (b.IsInitialized) b.Shutdown(); } catch (InvalidOperationException) { }
                (b as IDisposable)?.Dispose();
            }
        }
    }
}
