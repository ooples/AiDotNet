using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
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
/// A frozen sequential teacher's sparse top-K targets for many samples at once, run layer by layer (each layer over
/// every sub-batch before the next) with the head over a few samples at a time. A teacher whose weights stream to the
/// device then sends each layer once per group of samples instead of once per batch, and its head's full output (the
/// vocabulary logits of a language model) is never held. The targets must equal the per-batch teacher's, and the
/// distillation loops must use the runner on both the in-memory and the streaming path.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class LayerMajorTeacherTargetsTests
{
    private const int InputDim = 8, Classes = 12;

    /// <summary>A dense head that records the samples of every forward it runs.</summary>
    private sealed class RecordingHead : DenseLayer<float>
    {
        public RecordingHead(int outputs) : base(outputs, activationFunction: new IdentityActivation<float>()) { }
        public List<int> Samples { get; } = new();
        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            Samples.Add(input.Shape[0]);
            return base.ForwardTraced(input);
        }
    }

    // A supported per-sample teacher. Its logits are for the first input even when passed a whole batch.
    private sealed class SingleRowLayer : DenseLayer<float>
    {
        public SingleRowLayer(int outputs) : base(outputs, activationFunction: new IdentityActivation<float>()) { }

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
            => base.ForwardTraced(AiDotNetEngine.Current.TensorNarrow(input, 0, 0, 1));
    }

    private static NeuralNetwork<float> Teacher(ILayer<float>? head = null, ILayer<float>? hidden = null)
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: Classes,
            layers: new List<ILayer<float>>
            {
                hidden ?? new DenseLayer<float>(16, activationFunction: new SiLUActivation<float>()),
                head ?? new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
            });
        return new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
    }

    private static Tensor<float> Inputs(int rows, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>(new[] { rows, InputDim });
        for (int r = 0; r < rows; r++)
            for (int d = 0; d < InputDim; d++)
                x[r, d] = (float)((rng.NextDouble() - 0.5) * 2.0);
        return x;
    }

    private static void AssertSameTargets(
        (Tensor<float> P, Tensor<int> I) expected, (Tensor<float> P, Tensor<int> I) got, int rows, int k)
    {
        Assert.Equal(expected.P.Shape.ToArray(), got.P.Shape.ToArray());
        Assert.Equal(expected.I.Shape.ToArray(), got.I.Shape.ToArray());
        for (int r = 0; r < rows; r++)
        {
            var e = Enumerable.Range(0, k).ToDictionary(j => expected.I[r, j], j => expected.P[r, j]);
            for (int j = 0; j < k; j++)
            {
                Assert.True(e.TryGetValue(got.I[r, j], out float p), $"row {r}: class {got.I[r, j]} not in the per-batch top-K");
                Assert.True(Math.Abs(p - got.P[r, j]) <= 1e-5f, $"row {r} class {got.I[r, j]}: {got.P[r, j]} vs {p}");
            }
        }
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(6, 0)]
    [InlineData(64, 0)]
    [InlineData(6, 10)]   // a student narrower than the teacher: indices below the limit, full-width probabilities
    public void Run_gives_the_per_batch_teachers_targets(int subBatch, int classLimit)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            const int rows = 20, k = 4;
            var teacher = Teacher();
            var x = Inputs(rows, seed: 3);
            var sparse = new SparseTopKTailBucketDistillationStrategy<float>(k, temperature: 1.0, alpha: 0.5);
            var expected = sparse.ExtractTopKTargetsTensor(teacher.Predict(x), classLimit > 0 ? classLimit : Classes);
            var got = LayerMajorTeacherTargets<float>.TryRun(teacher, x, sparse, classLimit > 0 ? classLimit : Classes, subBatch)
                ?? throw new InvalidOperationException("The layer-major teacher declined a batched head.");
            AssertSameTargets(expected, got, rows, k);
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Fact]
    public void Run_never_runs_the_head_over_more_samples_than_a_chunk_holds()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        long chunkBytes = LayerMajorTeacherTargets<float>.HeadChunkBytes;
        try
        {
            const int rows = 20, k = 4, perChunk = 3;
            var head = new RecordingHead(Classes);
            var teacher = Teacher(head);
            var x = Inputs(rows, seed: 4);
            var sparse = new SparseTopKTailBucketDistillationStrategy<float>(k, temperature: 1.0, alpha: 0.5);
            var expected = sparse.ExtractTopKTargetsTensor(teacher.Predict(x), Classes);
            head.Samples.Clear();
            // Room for three samples' outputs (one row of Classes floats each).
            LayerMajorTeacherTargets<float>.HeadChunkBytes = perChunk * Classes * sizeof(float);
            var got = LayerMajorTeacherTargets<float>.TryRun(teacher, x, sparse, Classes, subBatch: 8)
                ?? throw new InvalidOperationException("The layer-major teacher declined a batched head.");
            Assert.NotEmpty(head.Samples);
            Assert.All(head.Samples, n => Assert.InRange(n, 1, perChunk));
            Assert.Equal(rows, head.Samples.Sum());
            AssertSameTargets(expected, got, rows, k);
        }
        finally
        {
            LayerMajorTeacherTargets<float>.HeadChunkBytes = chunkBytes;
            AiDotNetEngine.Current = previous;
        }
    }

    private static NeuralNetwork<float> Student()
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
        return new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Kd(
        NeuralNetwork<float> teacher, int epochs, List<float> losses)
        => new()
        {
            TeacherModel = teacher,
            Strategy = new SparseTopKTailBucketDistillationStrategy<float>(4, temperature: 1.0, alpha: 0.5),
            SparseTopK = 4,
            SparseTopKMinimumClasses = 4,
            Temperature = 1.0,
            Alpha = 0.5,
            BatchSize = 4,
            Epochs = epochs,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
            OnEpochComplete = (_, loss) => losses.Add(loss),
        };

    // Trains a student starting from studentParameters against teacher; returns the epoch losses and the runner's runs.
    private static async Task<(List<float> Losses, int Runs)> DistillInMemory(
        bool layerMajor, NeuralNetwork<float> teacher, Vector<float> studentParameters, Tensor<float> x, Tensor<float> y)
    {
        const int epochs = 3;
        var student = Student();
        _ = student.Predict(x);
        student.SetParameters(studentParameters);
        var losses = new List<float>();
        bool before = LayerMajorTeacherTargets<float>.Enabled;
        LayerMajorTeacherTargets<float>.Enabled = layerMajor;
        int runs0 = LayerMajorTeacherTargets<float>.Runs;
        try
        {
            _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(student)
                .ConfigureOptimizer(new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
                    student,
                    new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = epochs }))
                .ConfigureCompilation(CompilationOptions.Eager)
                .ConfigureKnowledgeDistillation(Kd(teacher, epochs, losses))
                .BuildAsync(x, y);
            return (losses, LayerMajorTeacherTargets<float>.Runs - runs0);
        }
        finally { LayerMajorTeacherTargets<float>.Enabled = before; }
    }

    [Fact]
    public async Task InMemory_distillation_runs_a_frozen_teacher_layer_major_with_the_same_result()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            const int rows = 24;
            var x = Inputs(rows, seed: 5);
            var y = new Tensor<float>(new[] { rows, Classes });
            for (int r = 0; r < rows; r++) y[r, r % Classes] = 1f;
            var teacher = Teacher();
            _ = teacher.Predict(x);
            var initial = Student();
            _ = initial.Predict(x);
            var parameters = initial.GetParameters();
            var perBatch = await DistillInMemory(layerMajor: false, teacher, parameters, x, y);
            var layerMajor = await DistillInMemory(layerMajor: true, teacher, parameters, x, y);
            Assert.Equal(0, perBatch.Runs);
            Assert.True(layerMajor.Runs > 0, "the in-memory distillation loop did not run the frozen teacher layer-major");
            Assert.Equal(perBatch.Losses.Count, layerMajor.Losses.Count);
            for (int e = 0; e < perBatch.Losses.Count; e++)
                Assert.True(Math.Abs(perBatch.Losses[e] - layerMajor.Losses[e]) <= 1e-4f * Math.Max(1f, Math.Abs(perBatch.Losses[e])),
                    $"epoch {e}: loss {layerMajor.Losses[e]} layer-major vs {perBatch.Losses[e]} per batch");
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Sparse_distillation_preserves_the_per_sample_teacher_fallback(bool singleRowHidden)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            const int rows = 8;
            var x = Inputs(rows, seed: 17);
            var y = new Tensor<float>(new[] { rows, Classes });
            for (int i = 0; i < rows; i++) y[i, i % Classes] = 1f;
            var teacher = singleRowHidden ? Teacher(hidden: new SingleRowLayer(16)) : Teacher(new SingleRowLayer(Classes));
            var initial = Student();
            _ = teacher.Predict(x);
            _ = initial.Predict(x);
            var parameters = initial.GetParameters();
            var expected = await DistillInMemory(false, teacher, parameters, x, y);
            var actual = await DistillInMemory(true, teacher, parameters, x, y);
            Assert.Equal(3, actual.Losses.Count);
            Assert.Equal(expected.Losses, actual.Losses);
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Fact(Timeout = 120000)]
    public async Task Streaming_distillation_runs_a_frozen_teacher_layer_major()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            const int rows = 24, epochs = 2;
            var inputs = new Tensor<float>[rows];
            var targets = new Tensor<float>[rows];
            var x = Inputs(rows, seed: 6);
            for (int r = 0; r < rows; r++)
            {
                inputs[r] = new Tensor<float>(new[] { InputDim });
                for (int d = 0; d < InputDim; d++) inputs[r][d] = x[r, d];
                targets[r] = new Tensor<float>(new[] { Classes });
                targets[r][r % Classes] = 1f;
            }
            var teacher = Teacher();
            var student = Student();
            var losses = new List<float>();
            int runs0 = LayerMajorTeacherTargets<float>.Runs;
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(student)
                .ConfigureOptimizer(new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
                    student,
                    new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = epochs }))
                .ConfigureCompilation(CompilationOptions.Eager)
                .ConfigureKnowledgeDistillation(Kd(teacher, epochs, losses))
                .ConfigureDataLoader(new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                    sampleCount: rows,
                    sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
                    batchSize: 12,
                    prefetchCount: 1,
                    numWorkers: 1))
                .BuildAsync();
            Assert.True(LayerMajorTeacherTargets<float>.Runs > runs0,
                "the streaming distillation step did not run the frozen teacher layer-major");
        }
        finally { AiDotNetEngine.Current = previous; }
    }
}
