using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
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
/// A teacher whose output is wider than the student's (a head padded past the shared class set): sparse top-K targets
/// keep the teacher's full-width softmax probabilities, take indices only below the student's width, and leave the
/// excluded mass to the tail bucket.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class SparseTopKWiderTeacherTests
{
    /// <summary>Makes the CPU engine, or the GPU engine (skipping when none is available), current until disposed.</summary>
    private sealed class EngineScope : IDisposable
    {
        private readonly IEngine _previous;
        private readonly DirectGpuTensorEngine? _gpu;

        public EngineScope(bool gpu)
        {
            _previous = AiDotNetEngine.Current;
            if (gpu)
            {
                _gpu = new DirectGpuTensorEngine();
                if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
                    Assert.True(_gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
                if (!_gpu.IsGpuAvailable)
                {
                    _gpu.Dispose();
                    Skip.If(true, "No DirectGpuTensorEngine available.");
                }
                AiDotNetEngine.Current = _gpu;
            }
            else
            {
                AiDotNetEngine.Current = new CpuEngine();
            }
        }

        public void Dispose()
        {
            AiDotNetEngine.Current = _previous;
            _gpu?.Dispose();
        }
    }

    private static float[,] TeacherLogits(int rows, int cols, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var z = new float[rows, cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                z[r, c] = (float)((rng.NextDouble() - 0.5) * 4.0);
        // Make an excluded class the row maximum in row 0, so an unrestricted top-K would pick it.
        z[0, cols - 1] = 5.0f;
        return z;
    }

    [SkippableTheory]
    [InlineData(false, 1.0)]
    [InlineData(false, 2.0)]
    [InlineData(true, 1.0)]
    [InlineData(true, 2.0)]
    public void ClassLimit_KeepsFullWidthProbabilities_AndIndicesBelowLimit(bool gpu, double temperature)
    {
        using var engine = new EngineScope(gpu);
        const int rows = 3, cols = 12, limit = 10, k = 4;
        var z = TeacherLogits(rows, cols, seed: 7);
        var logits = new Tensor<float>(new[] { rows, cols });
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                logits[r, c] = z[r, c];

        var strategy = new SparseTopKTailBucketDistillationStrategy<float>(k, temperature, alpha: 0.5);
        var (probs, indices) = strategy.ExtractTopKTargetsTensor(logits, limit);
        Assert.Equal(new[] { rows, k }, probs.Shape.ToArray());
        Assert.Equal(new[] { rows, k }, indices.Shape.ToArray());

        for (int r = 0; r < rows; r++)
        {
            double max = double.NegativeInfinity;
            for (int c = 0; c < cols; c++) max = Math.Max(max, z[r, c] / temperature);
            var p = new double[cols];
            double sum = 0;
            for (int c = 0; c < cols; c++) { p[c] = Math.Exp(z[r, c] / temperature - max); sum += p[c]; }
            for (int c = 0; c < cols; c++) p[c] /= sum;
            var expected = Enumerable.Range(0, limit).OrderByDescending(c => p[c]).Take(k).ToArray();

            var got = Enumerable.Range(0, k).Select(j => indices[r, j]).ToArray();
            Assert.All(got, id => Assert.InRange(id, 0, limit - 1));
            Assert.Equal(expected.OrderBy(c => c), got.OrderBy(c => c));
            for (int j = 0; j < k; j++)
                Assert.Equal(p[got[j]], probs[r, j], 5);

            // The tail bucket (1 - sum of the kept top-K) includes the excluded classes' mass.
            double kept = Enumerable.Range(0, k).Sum(j => (double)probs[r, j]);
            double excluded = p[limit] + p[limit + 1];
            Assert.True(1.0 - kept >= excluded - 1e-5, $"row {r}: tail {1.0 - kept} < excluded mass {excluded}");
        }
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ClassLimitAtOrPastWidth_IsThePlainExtraction(bool gpu)
    {
        using var engine = new EngineScope(gpu);
        var z = TeacherLogits(2, 12, seed: 3);
        var logits = new Tensor<float>(new[] { 2, 12 });
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 12; c++)
                logits[r, c] = z[r, c];
        var strategy = new SparseTopKTailBucketDistillationStrategy<float>(4, 1.0, 0.5);
        var (p0, i0) = strategy.ExtractTopKTargetsTensor(logits);
        foreach (int limit in new[] { 0, 12, 20 })
        {
            var (p1, i1) = strategy.ExtractTopKTargetsTensor(logits, limit);
            Assert.Equal(p0.ToArray(), p1.ToArray());
            Assert.Equal(i0.ToArray(), i1.ToArray());
        }
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Facade_TeacherWiderThanStudent_TrainsWithSparseTargets(bool gpu)
    {
        using var engine = new EngineScope(gpu);
        const int rows = 32, inputDim = 8, studentClasses = 10, teacherClasses = 12, epochs = 4;
        var rng = RandomHelper.CreateSeededRandom(5);
        var x = new Tensor<float>(new[] { rows, inputDim });
        var y = new Tensor<float>(new[] { rows, studentClasses });
        for (int r = 0; r < rows; r++)
        {
            y[r, r % studentClasses] = 1.0f;
            for (int d = 0; d < inputDim; d++)
                x[r, d] = (float)(rng.NextDouble() - 0.5);
        }

        var w = new float[inputDim, teacherClasses];
        for (int d = 0; d < inputDim; d++)
            for (int c = 0; c < teacherClasses; c++)
                w[d, c] = (float)((rng.NextDouble() - 0.5) * 3.0);
        int teacherCalls = 0;
        Tensor<float> Teacher(Tensor<float> input)
        {
            teacherCalls++;
            int b = input.Shape[0];
            var z = new Tensor<float>(new[] { b, teacherClasses });
            for (int r = 0; r < b; r++)
                for (int c = 0; c < teacherClasses; c++)
                {
                    float s = 0;
                    for (int d = 0; d < inputDim; d++) s += input[r, d] * w[d, c];
                    // The padded classes dominate, so an unrestricted top-K would select them.
                    z[r, c] = c >= studentClasses ? s + 3.0f : s;
                }
            return z;
        }

        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(16, activationFunction: new SiLUActivation<float>()),
            new DenseLayer<float>(studentClasses, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: inputDim,
            outputSize: studentClasses,
            layers: layers);
        var student = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        var optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = epochs });

        var losses = new List<float>();
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherForward = Teacher,
            Strategy = new SparseTopKTailBucketDistillationStrategy<float>(4, temperature: 1.0, alpha: 0.5),
            SparseTopK = 4,
            SparseTopKMinimumClasses = 4,
            Temperature = 1.0,
            Alpha = 0.5,
            BatchSize = 8,
            Epochs = epochs,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
            OnEpochComplete = (_, loss) => losses.Add(loss),
        };

        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(optimizer)
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd)
            .BuildAsync(x, y);

        Assert.True(teacherCalls > 0);
        Assert.Equal(epochs, losses.Count);
        Assert.All(losses, l => Assert.True(!float.IsNaN(l) && !float.IsInfinity(l), $"non-finite epoch loss {l}"));
        Assert.True(losses[losses.Count - 1] < losses[0], $"KD loss did not decrease: {losses[0]} -> {losses[losses.Count - 1]}");
    }
}
