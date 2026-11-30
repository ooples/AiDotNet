using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

public sealed class CompiledKnowledgeDistillationParityTests
{
    // float.IsFinite does not exist on .NET Framework 4.7.1.
    private static bool IsFiniteSingle(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

    /// <summary>
    /// A loader that implements only the streaming interface (no in-memory features), so a build takes the streaming
    /// supervised route and its streaming distillation step. Yields the rows of a 2-D tensor in order, in fixed batches.
    /// </summary>
    private sealed class RowStreamingLoader : IStreamingDataLoader<float, Tensor<float>, Tensor<float>>
    {
        private readonly Tensor<float>[] _inputs;
        private readonly Tensor<float>[] _targets;

        public RowStreamingLoader(Tensor<float> x, Tensor<float> y, int batchSize)
        {
            _inputs = Rows(x);
            _targets = Rows(y);
            BatchSize = batchSize;
        }

        private static Tensor<float>[] Rows(Tensor<float> matrix)
        {
            int rows = matrix.Shape[0];
            int cols = matrix.Shape[1];
            var data = matrix.ToArray();
            return Enumerable.Range(0, rows)
                .Select(r => new Tensor<float>(data.Skip(r * cols).Take(cols).ToArray(), new[] { cols }))
                .ToArray();
        }

        public int BatchesServed { get; private set; }

        public string Name => nameof(RowStreamingLoader);

        public string Description => "Streams tensor rows in fixed batches.";

        public bool IsLoaded { get; private set; }

        public int SampleCount => _inputs.Length;

        public int TotalCount => _inputs.Length;

        public int CurrentIndex => 0;

        public int BatchCount => (_inputs.Length + BatchSize - 1) / BatchSize;

        public int CurrentBatchIndex => 0;

        public double Progress => 0.0;

        public int BatchSize { get; set; }

        public int PrefetchCount => 1;

        public int NumWorkers => 1;

        public Task LoadAsync(CancellationToken cancellationToken = default)
        {
            IsLoaded = true;
            return Task.CompletedTask;
        }

        public void Unload() => IsLoaded = false;

        public void Reset()
        {
        }

        public IEnumerable<(Tensor<float>[] Inputs, Tensor<float>[] Outputs)> GetBatches(
            bool shuffle = true,
            bool dropLast = false,
            int? seed = null)
        {
            for (int offset = 0; offset < _inputs.Length; offset += BatchSize)
            {
                int take = Math.Min(BatchSize, _inputs.Length - offset);
                if (dropLast && take < BatchSize)
                    yield break;
                BatchesServed++;
                yield return (_inputs.Skip(offset).Take(take).ToArray(), _targets.Skip(offset).Take(take).ToArray());
            }
        }

        public async IAsyncEnumerable<(Tensor<float>[] Inputs, Tensor<float>[] Outputs)> GetBatchesAsync(
            bool shuffle = true,
            bool dropLast = false,
            int? seed = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            foreach (var batch in GetBatches(shuffle, dropLast, seed))
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.Yield();
                yield return batch;
            }
        }
    }

    private sealed class ForwardCountingDenseLayer : DenseLayer<float>
    {
        public int ForwardCallCount { get; private set; }
        public int TrainingModeForwardCount { get; private set; }
        public int EvalModeForwardCount { get; private set; }

        public ForwardCountingDenseLayer(int outputSize, IActivationFunction<float> activation)
            : base(outputSize, activationFunction: activation)
        {
        }

        public void ResetCounts()
        {
            ForwardCallCount = 0;
            TrainingModeForwardCount = 0;
            EvalModeForwardCount = 0;
        }

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            ForwardCallCount++;
            if (IsTrainingMode)
            {
                TrainingModeForwardCount++;
            }
            else
            {
                EvalModeForwardCount++;
            }
            return base.ForwardTraced(input);
        }
    }

    private sealed class PreSplitTestDataSplitter : AiDotNet.Preprocessing.DataPreparation.IDataSplitter<float>
    {
        private readonly Tensor<float> _evalX;
        private readonly Tensor<float> _evalY;

        public PreSplitTestDataSplitter(Tensor<float> evalX, Tensor<float> evalY)
        {
            _evalX = evalX;
            _evalY = evalY;
        }

        public int NumSplits => 1;
        public bool RequiresLabels => false;
        public bool SupportsValidation => true;
        public string Description => "Pre-split test partition";

        public AiDotNet.Preprocessing.DataPreparation.DataSplitResult<float> Split(Matrix<float> X, Vector<float>? y = null)
            => throw new NotSupportedException();

        public AiDotNet.Preprocessing.DataPreparation.TensorSplitResult<float> SplitTensor(Tensor<float> X, Tensor<float>? y = null)
        {
            var trainIdx = new int[X.Shape[0]];
            for (int i = 0; i < trainIdx.Length; i++) trainIdx[i] = i;
            var evalIdx = new int[_evalX.Shape[0]];
            for (int i = 0; i < evalIdx.Length; i++) evalIdx[i] = i;
            return new AiDotNet.Preprocessing.DataPreparation.TensorSplitResult<float>
            {
                XTrain = X,
                yTrain = y ?? _evalY,
                XValidation = _evalX,
                yValidation = _evalY,
                XTest = _evalX,
                yTest = _evalY,
                TrainIndices = trainIdx,
                ValidationIndices = evalIdx,
                TestIndices = evalIdx,
            };
        }

        public IEnumerable<AiDotNet.Preprocessing.DataPreparation.DataSplitResult<float>> GetSplits(Matrix<float> X, Vector<float>? y = null)
        {
            yield return Split(X, y);
        }

        public IEnumerable<AiDotNet.Preprocessing.DataPreparation.TensorSplitResult<float>> GetTensorSplits(Tensor<float> X, Tensor<float>? y = null)
        {
            yield return SplitTensor(X, y);
        }
    }

    private sealed class MockFusedDistillationEngine : CpuEngine
    {
        public int KlCeCallCount { get; private set; }
        public int SparseTopKCallCount { get; private set; }
        public int TempSoftmaxTopKCallCount { get; private set; }

        public Tensor<T> TensorDistillationKlCrossEntropy<T>(
            Tensor<T> studentLogits,
            Tensor<T> teacherLogits,
            Tensor<T>? trueTargets = null,
            Tensor<int>? trueTargetIndices = null,
            double temperature = 1.0,
            double alpha = 0.0)
        {
            KlCeCallCount++;
            int cols = studentLogits.Rank <= 1 ? studentLogits.Length : studentLogits.Shape[studentLogits.Rank - 1];
            int rows = studentLogits.Length / Math.Max(1, cols);
            bool hasLabels = (trueTargets is not null && trueTargets.Length > 0)
                || (trueTargetIndices is not null && trueTargetIndices.Length > 0);
            return DistillationTensorEngineBridge<T>.DistillationKlCrossEntropyFallback(
                this,
                studentLogits,
                teacherLogits,
                trueTargets,
                trueTargetIndices,
                rows,
                cols,
                temperature,
                hasLabels ? alpha : 0.0,
                hasLabels);
        }

        public Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
            Tensor<T> studentLogits,
            Tensor<T> teacherTopProbs,
            Tensor<int> teacherTopIndices,
            Tensor<T>? trueTargets = null,
            Tensor<int>? trueTargetIndices = null,
            double temperature = 1.0,
            double alpha = 0.0)
        {
            SparseTopKCallCount++;
            int cols = studentLogits.Rank <= 1 ? studentLogits.Length : studentLogits.Shape[studentLogits.Rank - 1];
            int rows = studentLogits.Length / Math.Max(1, cols);
            int k = teacherTopProbs.Rank <= 1 ? teacherTopProbs.Length / rows : teacherTopProbs.Shape[teacherTopProbs.Rank - 1];
            bool hasLabels = (trueTargets is not null && trueTargets.Length > 0)
                || (trueTargetIndices is not null && trueTargetIndices.Length > 0);
            return DistillationTensorEngineBridge<T>.SparseTopKTailDistillationLossFallback(
                this,
                studentLogits,
                teacherTopProbs,
                teacherTopIndices,
                trueTargets,
                trueTargetIndices,
                precomputedFlatTopIndices: null,
                rows,
                cols,
                k,
                temperature,
                hasLabels ? alpha : 0.0,
                hasLabels);
        }

        public (Tensor<T> TopProbs, Tensor<int> TopIndices) TensorTemperatureSoftmaxTopK<T>(
            Tensor<T> logits,
            double temperature,
            int k)
        {
            TempSoftmaxTopKCallCount++;
            int cols = logits.Rank <= 1 ? logits.Length : logits.Shape[logits.Rank - 1];
            return DistillationTensorEngineBridge<T>.TemperatureSoftmaxTopKFallback(
                this,
                logits,
                temperature,
                Math.Min(k, cols));
        }
    }

    private static (NeuralNetwork<float> Net, ForwardCountingDenseLayer HiddenLayer) CreateSeededStudentWithCounter(
        int inputDim,
        int hiddenDim,
        int numClasses,
        int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var hidden = new ForwardCountingDenseLayer(hiddenDim, new SiLUActivation<float>());
        var head = new DenseLayer<float>(numClasses, activationFunction: new IdentityActivation<float>());
        var layers = new List<ILayer<float>> { hidden, head };

        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: inputDim,
            outputSize: numClasses,
            layers: layers);

        var net = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, inputDim }));
        var p = net.GetParameters();
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.15);
        }
        net.UpdateParameters(p);
        hidden.ResetCounts();
        return (net, hidden);
    }

    private static AdamWOptimizer<float, Tensor<float>, Tensor<float>> CreateMatchedAdamW(
        NeuralNetwork<float> model,
        double lr = 0.015,
        int maxIterations = 5)
    {
        return new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            model,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                WeightDecay = 0.01,
                MaxIterations = maxIterations,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = 1.0,
            });
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CompiledDistillationBatch_ResponseKd_RebindsChangingInputsTeacherAndLabelsAcrossFiveSteps(bool useIntegerLabels)
    {
        const int batch = 4;
        const int inputDim = 10;
        const int hiddenDim = 16;
        const int vocab = 24;
        const int steps = 5;

        var (compiledNet, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, vocab, seed: 101);
        var (eagerNet, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, vocab, seed: 101);
        var (staleControlNet, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, vocab, seed: 101);

        var compiledOpt = CreateMatchedAdamW(compiledNet);
        var eagerOpt = CreateMatchedAdamW(eagerNet);
        var staleOpt = CreateMatchedAdamW(staleControlNet);

        var compiledAdapter = new DistillationLossAdapter<float>(new DistillationLoss<float>(temperature: 2.0, alpha: 0.45));
        var eagerAdapter = new DistillationLossAdapter<float>(new DistillationLoss<float>(temperature: 2.0, alpha: 0.45));
        var staleAdapter = new DistillationLossAdapter<float>(new DistillationLoss<float>(temperature: 2.0, alpha: 0.45));

        var rng = RandomHelper.CreateSeededRandom(2026);
        Tensor<float>? step0OneHot = null;
        Tensor<int>? step0Indices = null;

        for (int step = 0; step < steps; step++)
        {
            var x = new Tensor<float>(new[] { batch, inputDim });
            var teacherLogits = new Tensor<float>(new[] { batch, vocab });
            var oneHot = new Tensor<float>(new[] { batch, vocab });
            var indices = new Tensor<int>(new[] { batch });

            for (int r = 0; r < batch; r++)
            {
                int cls = (step * 5 + r * 3 + 1) % vocab;
                oneHot[r, cls] = 1.0f;
                indices[r] = cls;
                for (int d = 0; d < inputDim; d++)
                {
                    x[r, d] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.8);
                }
                for (int c = 0; c < vocab; c++)
                {
                    teacherLogits[r, c] = (float)((rng.NextDouble() * 2.0 - 1.0) * 2.5);
                }
            }

            step0OneHot ??= oneHot;
            step0Indices ??= indices;

            if (useIntegerLabels)
            {
                compiledAdapter.CurrentTrueLabelIndices = indices;
                eagerAdapter.CurrentTrueLabelIndices = indices;
                staleAdapter.CurrentTrueLabelIndices = step0Indices;
            }
            else
            {
                compiledAdapter.CurrentTrueLabelBatch = oneHot;
                eagerAdapter.CurrentTrueLabelBatch = oneHot;
                staleAdapter.CurrentTrueLabelBatch = step0OneHot;
            }

            float compiledLoss;
            using (TensorCodecOptions.Push(new TensorCodecOptions { EnableCompilation = true }))
            {
                compiledLoss = compiledNet.TrainDistillationBatch(x, teacherLogits, compiledAdapter, compiledOpt);
            }

            float eagerLoss;
            float staleLoss;
            using (TensorCodecOptions.Push(new TensorCodecOptions { EnableCompilation = false }))
            {
                eagerLoss = eagerNet.TrainDistillationBatch(x, teacherLogits, eagerAdapter, eagerOpt);
                staleLoss = staleControlNet.TrainDistillationBatch(x, teacherLogits, staleAdapter, staleOpt);
            }

            Assert.True(Math.Abs(compiledLoss - eagerLoss) < 1e-5f,
                $"Step {step} loss mismatch (useIntegerLabels={useIntegerLabels}): compiled={compiledLoss:F7}, eager={eagerLoss:F7}");

            if (step > 0)
            {
                Assert.True(Math.Abs(compiledLoss - staleLoss) > 1e-4f,
                    $"Step {step} compiled loss matched stale step-0 label loss ({staleLoss:F7}); trueLabels were not distinct.");
            }
        }

        Assert.True(compiledNet.FusedSession.IsCommitted, "Expected compiled TrainDistillationBatch to commit onto FusedTrainingSession.");

        var compiledParams = compiledNet.GetParameters();
        var eagerParams = eagerNet.GetParameters();
        var staleParams = staleControlNet.GetParameters();

        float maxCompiledVsEagerDiff = 0.0f;
        float maxCompiledVsStaleDiff = 0.0f;
        for (int i = 0; i < compiledParams.Length; i++)
        {
            float diffEager = Math.Abs(compiledParams[i] - eagerParams[i]);
            float diffStale = Math.Abs(compiledParams[i] - staleParams[i]);
            // Per element, so a NaN or infinite difference fails instead of leaving the running maximum unchanged.
            Assert.True(diffEager < 1e-5f, $"Compiled vs eager parameter {i} diff {diffEager:E4} is not below 1e-5.");
            Assert.True(IsFiniteSingle(diffStale), $"Compiled vs stale parameter {i} diff {diffStale} is not finite.");
            if (diffEager > maxCompiledVsEagerDiff) maxCompiledVsEagerDiff = diffEager;
            if (diffStale > maxCompiledVsStaleDiff) maxCompiledVsStaleDiff = diffStale;
        }

        Assert.True(maxCompiledVsEagerDiff < 1e-5f,
            $"Compiled vs eager parameter max diff {maxCompiledVsEagerDiff:E4} exceeded 1e-5.");
        Assert.True(maxCompiledVsStaleDiff > 1e-4f,
            $"Compiled parameters did not diverge from stale step-0 label control (max diff {maxCompiledVsStaleDiff:E4}).");
    }

    [Fact]
    public void CompiledDistillationBatch_SparseTopKTail_RebindsPreExtractedSparseTargetsAndTrueIndicesAcrossFiveSteps()
    {
        const int batch = 4;
        const int inputDim = 10;
        const int hiddenDim = 16;
        const int vocab = 48;
        const int topK = 6;
        const int steps = 5;

        var (compiledNet, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, vocab, seed: 303);
        var (eagerNet, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, vocab, seed: 303);
        var compiledOpt = CreateMatchedAdamW(compiledNet);
        var eagerOpt = CreateMatchedAdamW(eagerNet);

        var sparseCompiled = new SparseTopKTailBucketDistillationStrategy<float>(topK: topK, temperature: 2.0, alpha: 0.4);
        var sparseEager = new SparseTopKTailBucketDistillationStrategy<float>(topK: topK, temperature: 2.0, alpha: 0.4);
        var compiledAdapter = new DistillationLossAdapter<float>(sparseCompiled);
        var eagerAdapter = new DistillationLossAdapter<float>(sparseEager);

        var rng = RandomHelper.CreateSeededRandom(4040);

        for (int step = 0; step < steps; step++)
        {
            var x = new Tensor<float>(new[] { batch, inputDim });
            var teacherLogits = new Tensor<float>(new[] { batch, vocab });
            var labelIndices = new Tensor<int>(new[] { batch });

            for (int r = 0; r < batch; r++)
            {
                labelIndices[r] = (step * 7 + r * 11 + 3) % vocab;
                for (int d = 0; d < inputDim; d++)
                {
                    x[r, d] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.75);
                }
                for (int c = 0; c < vocab; c++)
                {
                    teacherLogits[r, c] = (float)((rng.NextDouble() * 2.0 - 1.0) * 3.0);
                }
            }

            var (topProbs, topIndices) = sparseCompiled.ExtractTopKTargetsTensor(teacherLogits);
            compiledAdapter.SetPreExtractedSparseTeacherTargets(topIndices, vocab);
            compiledAdapter.CurrentTrueLabelIndices = labelIndices;

            eagerAdapter.SetPreExtractedSparseTeacherTargets(topIndices, vocab);
            eagerAdapter.CurrentTrueLabelIndices = labelIndices;

            float compiledLoss;
            using (TensorCodecOptions.Push(new TensorCodecOptions { EnableCompilation = true }))
            {
                compiledLoss = compiledNet.TrainDistillationBatch(x, topProbs, compiledAdapter, compiledOpt);
            }

            float eagerLoss;
            using (TensorCodecOptions.Push(new TensorCodecOptions { EnableCompilation = false }))
            {
                eagerLoss = eagerNet.TrainDistillationBatch(x, topProbs, eagerAdapter, eagerOpt);
            }

            Assert.True(Math.Abs(compiledLoss - eagerLoss) < 1e-5f,
                $"Sparse Top-K step {step} loss mismatch: compiled={compiledLoss:F7}, eager={eagerLoss:F7}");
        }

        Assert.True(compiledNet.FusedSession.IsCommitted, "Expected Sparse Top-K TrainDistillationBatch to commit onto FusedTrainingSession.");

        var compiledParams = compiledNet.GetParameters();
        var eagerParams = eagerNet.GetParameters();
        float maxDiff = 0.0f;
        for (int i = 0; i < compiledParams.Length; i++)
        {
            float d = Math.Abs(compiledParams[i] - eagerParams[i]);
            Assert.True(d < 1e-5f, $"Sparse Top-K compiled vs eager parameter {i} diff {d:E4} is not below 1e-5.");
            if (d > maxDiff) maxDiff = d;
        }
        Assert.True(maxDiff < 1e-5f, $"Sparse Top-K compiled vs eager parameter max diff {maxDiff:E4} exceeded 1e-5.");
    }

    [Fact]
    public async Task AiModelBuilder_BuildAsyncAndStreaming_ExecuteExactlyOneStudentForwardPerBatchAndPreserveLossReporting()
    {
        const int rows = 16;
        const int inputDim = 8;
        const int hiddenDim = 12;
        const int numClasses = 32;
        const int batchSize = 4;
        const int epochs = 3;
        const int expectedBatches = (rows / batchSize) * epochs;

        var rng = RandomHelper.CreateSeededRandom(515);
        var x = new Tensor<float>(new[] { rows, inputDim });
        var y = new Tensor<float>(new[] { rows, numClasses });
        for (int r = 0; r < rows; r++)
        {
            int cls = r % numClasses;
            y[r, cls] = 1.0f;
            for (int d = 0; d < inputDim; d++)
            {
                x[r, d] = (d % 4 == cls % 4 ? 1.1f : -0.2f) + (float)((rng.NextDouble() - 0.5) * 0.1);
            }
        }

        var (teacher, teacherHidden) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 12);

        // 1. In-memory BuildAsync: verify exact 1 student forward per batch under eager mode (no duplicate Predict + CalculateBatchLoss)
        //    and verify compiled BuildAsync commits onto FusedTrainingSession and decreases KD loss.
        var (studentBuild, hiddenBuild) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 34);
        var epochLosses = new List<float>();
        int trainingForwardsDuringKd = -1;
        int evalForwardsDuringKd = -1;
        var optBuild = CreateMatchedAdamW(studentBuild, lr: 0.02, maxIterations: epochs);
        var kdBuild = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = teacher,
            SparseTopK = 8,
            SparseTopKMinimumClasses = 16,
            Temperature = 2.0,
            Alpha = 0.3,
            BatchSize = batchSize,
            Epochs = epochs,
            ValidateAfterEpoch = false,
            OnEpochComplete = (epoch, loss) =>
            {
                epochLosses.Add(loss);
                if (epoch == epochs - 1)
                {
                    trainingForwardsDuringKd = hiddenBuild.TrainingModeForwardCount;
                    evalForwardsDuringKd = hiddenBuild.EvalModeForwardCount;
                }
            },
        };

        hiddenBuild.ResetCounts();
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(studentBuild)
            .ConfigureOptimizer(optBuild)
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureDataSplitter(new PreSplitTestDataSplitter(x, y))
            .ConfigureKnowledgeDistillation(kdBuild)
            .BuildAsync(x, y);

        Assert.Equal(expectedBatches, trainingForwardsDuringKd);
        Assert.Equal(0, evalForwardsDuringKd);
        Assert.Equal(epochs, epochLosses.Count);
        Assert.True(epochLosses[epochLosses.Count - 1] < epochLosses[0],
            $"Expected BuildAsync KD epoch loss to decrease: {epochLosses[0]:F6} -> {epochLosses[epochLosses.Count - 1]:F6}");

        // Post-KD standard Train should run cleanly against CrossEntropyLoss after EndDistillationTrainingSession.
        studentBuild.Train(x, y);

        // Verify default AutoCompiled BuildAsync traces ForwardTraced once on step 0, replays the compiled plan
        // across all remaining batches with zero extra Predict calls, and matches eager KD losses.
        var (studentCompiledBuild, hiddenCompiledBuild) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 34);
        var compiledEpochLosses = new List<float>();
        int compiledTraceForwardsDuringKd = -1;
        int compiledEvalForwardsDuringKd = -1;
        var optCompiledBuild = CreateMatchedAdamW(studentCompiledBuild, lr: 0.02, maxIterations: epochs);
        var kdCompiledBuild = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = teacher,
            SparseTopK = 8,
            SparseTopKMinimumClasses = 16,
            Temperature = 2.0,
            Alpha = 0.3,
            BatchSize = batchSize,
            Epochs = epochs,
            ValidateAfterEpoch = false,
            OnEpochComplete = (epoch, loss) =>
            {
                compiledEpochLosses.Add(loss);
                if (epoch == epochs - 1)
                {
                    compiledTraceForwardsDuringKd = hiddenCompiledBuild.TrainingModeForwardCount;
                    compiledEvalForwardsDuringKd = hiddenCompiledBuild.EvalModeForwardCount;
                }
            },
        };
        hiddenCompiledBuild.ResetCounts();
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(studentCompiledBuild)
            .ConfigureOptimizer(optCompiledBuild)
            .ConfigureDataSplitter(new PreSplitTestDataSplitter(x, y))
            .ConfigureKnowledgeDistillation(kdCompiledBuild)
            .BuildAsync(x, y);

        Assert.Equal(1, compiledTraceForwardsDuringKd);
        Assert.True(compiledEvalForwardsDuringKd <= 1,
            $"Expected at most 1 step-0 shape-warmup forward during {expectedBatches} compiled KD batches, got {compiledEvalForwardsDuringKd}.");
        Assert.Equal(epochs, compiledEpochLosses.Count);
        for (int e = 0; e < epochs; e++)
        {
            Assert.True(Math.Abs(compiledEpochLosses[e] - epochLosses[e]) < 1e-4f,
                $"Epoch {e} compiled vs eager BuildAsync KD loss mismatch: {compiledEpochLosses[e]:F7} vs {epochLosses[e]:F7}");
        }

        // 2. Streaming KD path through a streaming-only loader (the in-memory loader would take the route above):
        // verify 1 student forward per batch under Eager (never 2x).
        var (studentStream, hiddenStream) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 56);
        var optStream = CreateMatchedAdamW(studentStream, lr: 0.02, maxIterations: 2);
        var loader = new RowStreamingLoader(x, y, batchSize);
        var kdStream = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = teacher,
            SparseTopK = 8,
            SparseTopKMinimumClasses = 16,
            Temperature = 2.0,
            Alpha = 0.3,
            BatchSize = batchSize,
            Epochs = 2,
            ValidateAfterEpoch = false,
        };

        teacherHidden.ResetCounts();
        hiddenStream.ResetCounts();
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(studentStream)
            .ConfigureOptimizer(optStream)
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kdStream)
            .ConfigureDataLoader(loader)
            .BuildAsync();

        // Exact 1:1 student training forward per teacher batch forward, and at most 1 post-build result Predict
        // (never per-batch duplicate student Predict calls).
        Assert.True(teacherHidden.EvalModeForwardCount >= 4, "Expected teacher to execute multiple batch forwards.");
        Assert.Equal(teacherHidden.EvalModeForwardCount, hiddenStream.TrainingModeForwardCount);
        Assert.True(hiddenStream.EvalModeForwardCount <= 1,
            $"Expected at most 1 post-build Predict call across {teacherHidden.EvalModeForwardCount} streaming KD batches, got {hiddenStream.EvalModeForwardCount}.");
        // Two epochs of rows / batchSize batches, each distilled exactly once.
        const int streamedBatches = (rows / batchSize) * 2;
        Assert.Equal(streamedBatches, loader.BatchesServed);
        Assert.Equal(streamedBatches, teacherHidden.EvalModeForwardCount);

        // The streaming distillation session is closed afterwards: the same student trains normally without a teacher.
        var beforeOrdinary = studentStream.GetParameters().ToArray();
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(studentStream)
            .ConfigureOptimizer(CreateMatchedAdamW(studentStream, lr: 0.02, maxIterations: 1))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureDataLoader(new RowStreamingLoader(x, y, batchSize))
            .BuildAsync();
        var afterOrdinary = studentStream.GetParameters().ToArray();
        Assert.All(afterOrdinary, v => Assert.True(IsFiniteSingle(v)));
        Assert.Contains(Enumerable.Range(0, afterOrdinary.Length), i => afterOrdinary[i] != beforeOrdinary[i]);
    }

    [Fact]
    public void DistillationTensorEngineBridge_BindsCustomEngineDelegatesAndMatchesDoubleReference()
    {
        const int rows = 3;
        const int cols = 16;
        const int topK = 5;
        var rng = RandomHelper.CreateSeededRandom(909);

        var studentF = new Tensor<float>(new[] { rows, cols });
        var teacherF = new Tensor<float>(new[] { rows, cols });
        var studentD = new Tensor<double>(new[] { rows, cols });
        var teacherD = new Tensor<double>(new[] { rows, cols });
        var labelsIdx = new Tensor<int>(new[] { rows });
        var labelsOneHotD = new Tensor<double>(new[] { rows, cols });

        for (int r = 0; r < rows; r++)
        {
            int cls = (r * 5 + 2) % cols;
            labelsIdx[r] = cls;
            labelsOneHotD[r, cls] = 1.0;
            for (int c = 0; c < cols; c++)
            {
                double sv = (rng.NextDouble() * 2.0 - 1.0) * 2.0;
                double tv = (rng.NextDouble() * 2.0 - 1.0) * 2.0;
                studentF[r, c] = (float)sv;
                teacherF[r, c] = (float)tv;
                studentD[r, c] = sv;
                teacherD[r, c] = tv;
            }
        }

        var mockEngine = new MockFusedDistillationEngine();

        var (topProbs, topIndices) = DistillationTensorEngineBridge<float>.TemperatureSoftmaxTopK(
            mockEngine, teacherF, temperature: 2.0, k: topK);
        Assert.Equal(1, mockEngine.TempSoftmaxTopKCallCount);
        Assert.Equal(new[] { rows, topK }, topProbs.Shape.ToArray());

        Tensor<float> klLoss;
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> klGrads;
        using (var tape = new GradientTape<float>())
        {
            klLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
                mockEngine, studentF, teacherF, trueTargets: null, trueTargetIndices: labelsIdx, temperature: 2.0, alpha: 0.35);
            klGrads = tape.ComputeGradients(klLoss, new[] { studentF });
        }
        Assert.Equal(1, mockEngine.KlCeCallCount);

        var refKd = new DistillationLoss<double>(temperature: 2.0, alpha: 0.35);
        double expectedKlLoss = refKd.ComputeLoss(studentD.ToMatrix(), teacherD.ToMatrix(), labelsOneHotD.ToMatrix());
        var expectedKlGrad = refKd.ComputeGradient(studentD.ToMatrix(), teacherD.ToMatrix(), labelsOneHotD.ToMatrix());

        Assert.True(Math.Abs(klLoss.GetFlat(0) - expectedKlLoss) < 2e-5,
            $"KL loss mismatch: actual={klLoss.GetFlat(0):F7}, expected={expectedKlLoss:F7}");
        var actualKlGrad = klGrads[studentF];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                Assert.True(Math.Abs(actualKlGrad[r, c] - expectedKlGrad[r, c]) < 2e-5,
                    $"KL grad mismatch at [{r},{c}]: actual={actualKlGrad[r, c]:F7}, expected={expectedKlGrad[r, c]:F7}");
            }
        }

        Tensor<float> sparseLoss;
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> sparseGrads;
        using (var tape = new GradientTape<float>())
        {
            sparseLoss = DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLoss(
                mockEngine, studentF, topProbs, topIndices, trueTargets: null, trueTargetIndices: labelsIdx, temperature: 2.0, alpha: 0.35);
            sparseGrads = tape.ComputeGradients(sparseLoss, new[] { studentF });
        }
        Assert.Equal(1, mockEngine.SparseTopKCallCount);

        var refSparse = new SparseTopKTailBucketDistillationStrategy<double>(topK: topK, temperature: 2.0, alpha: 0.35);
        double expectedSparseLoss = refSparse.ComputeLoss(studentD.ToMatrix(), teacherD.ToMatrix(), labelsOneHotD.ToMatrix());
        var expectedSparseGrad = refSparse.ComputeGradient(studentD.ToMatrix(), teacherD.ToMatrix(), labelsOneHotD.ToMatrix());

        Assert.True(Math.Abs(sparseLoss.GetFlat(0) - expectedSparseLoss) < 2e-5,
            $"Sparse Top-K loss mismatch: actual={sparseLoss.GetFlat(0):F7}, expected={expectedSparseLoss:F7}");
        var actualSparseGrad = sparseGrads[studentF];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                Assert.True(Math.Abs(actualSparseGrad[r, c] - expectedSparseGrad[r, c]) < 2e-5,
                    $"Sparse Top-K grad mismatch at [{r},{c}]: actual={actualSparseGrad[r, c]:F7}, expected={expectedSparseGrad[r, c]:F7}");
            }
        }

        // Also verify AiDotNetEngine.Current (0.154.0 fallback OR LocalTensors IEngine open-delegate binding)
        // on 3D [1, rows, cols] causal-LM shaped logits + 2D [1, rows] integer targets.
        // Name-only: the engine declares several overloads of the method, so a GetMethod(name) lookup would be ambiguous.
        bool expectedEngineMethods = typeof(IEngine).GetMethods().Any(m => m.Name == "TensorDistillationKlCrossEntropy");
        Assert.Equal(expectedEngineMethods, DistillationTensorEngineBridge<float>.HasEngineKlCrossEntropy);
        Assert.Equal(expectedEngineMethods, DistillationTensorEngineBridge<float>.HasEngineSparseTopKTail);
        Assert.Equal(expectedEngineMethods, DistillationTensorEngineBridge<float>.HasEngineTemperatureSoftmaxTopK);

        var activeEngine = AiDotNetEngine.Current;
        var student3D = studentF.Reshape(new[] { 1, rows, cols });
        var teacher3D = teacherF.Reshape(new[] { 1, rows, cols });
        var labels2D = labelsIdx.Reshape(new[] { 1, rows });

        var (liveTopProbs, liveTopIndices) = DistillationTensorEngineBridge<float>.TemperatureSoftmaxTopK(
            activeEngine, teacher3D, temperature: 2.0, k: topK);
        Assert.Equal(new[] { 1, rows, topK }, liveTopProbs.Shape.ToArray());

        Tensor<float> liveKlLoss;
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> liveKlGrads;
        using (var tape = new GradientTape<float>())
        {
            liveKlLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
                activeEngine, student3D, teacher3D, trueTargets: null, trueTargetIndices: labels2D, temperature: 2.0, alpha: 0.35);
            liveKlGrads = tape.ComputeGradients(liveKlLoss, new[] { student3D });
        }
        Assert.True(Math.Abs(liveKlLoss.GetFlat(0) - expectedKlLoss) < 2e-5,
            $"Live engine 3D KL loss mismatch: actual={liveKlLoss.GetFlat(0):F7}, expected={expectedKlLoss:F7}");
        Assert.Equal(new[] { 1, rows, cols }, liveKlGrads[student3D].Shape.ToArray());

        Tensor<float> liveSparseLoss;
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> liveSparseGrads;
        using (var tape = new GradientTape<float>())
        {
            liveSparseLoss = DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLoss(
                activeEngine, student3D, liveTopProbs, liveTopIndices, trueTargets: null, trueTargetIndices: labels2D, temperature: 2.0, alpha: 0.35);
            liveSparseGrads = tape.ComputeGradients(liveSparseLoss, new[] { student3D });
        }
        Assert.True(Math.Abs(liveSparseLoss.GetFlat(0) - expectedSparseLoss) < 2e-5,
            $"Live engine 3D Sparse Top-K loss mismatch: actual={liveSparseLoss.GetFlat(0):F7}, expected={expectedSparseLoss:F7}");
        var liveGrad2D = liveSparseGrads[student3D].Reshape(new[] { rows, cols });
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                Assert.True(Math.Abs(liveGrad2D[r, c] - expectedSparseGrad[r, c]) < 2e-5,
                    $"Live engine 3D Sparse Top-K grad mismatch at [{r},{c}]: actual={liveGrad2D[r, c]:F7}, expected={expectedSparseGrad[r, c]:F7}");
            }
        }
    }
}
