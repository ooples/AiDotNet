using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.CreditAssignment;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

public sealed class CompiledKnowledgeDistillationParityTests
{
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
        Assert.Equal("compiled_plan", compiledNet.LastDistillationExecutionRoute);
        Assert.Equal("eager_tape", eagerNet.LastDistillationExecutionRoute);

        var compiledParams = compiledNet.GetParameters();
        var eagerParams = eagerNet.GetParameters();
        var staleParams = staleControlNet.GetParameters();

        float maxCompiledVsEagerDiff = 0.0f;
        float maxCompiledVsStaleDiff = 0.0f;
        for (int i = 0; i < compiledParams.Length; i++)
        {
            float diffEager = Math.Abs(compiledParams[i] - eagerParams[i]);
            float diffStale = Math.Abs(compiledParams[i] - staleParams[i]);
            Assert.False(float.IsNaN(diffEager) || float.IsInfinity(diffEager), $"Non-finite eager difference at parameter {i}.");
            Assert.False(float.IsNaN(diffStale) || float.IsInfinity(diffStale), $"Non-finite stale-control difference at parameter {i}.");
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
        Assert.Equal("compiled_plan", compiledNet.LastDistillationExecutionRoute);
        Assert.Equal("eager_tape", eagerNet.LastDistillationExecutionRoute);

        var compiledParams = compiledNet.GetParameters();
        var eagerParams = eagerNet.GetParameters();
        float maxDiff = 0.0f;
        for (int i = 0; i < compiledParams.Length; i++)
        {
            float d = Math.Abs(compiledParams[i] - eagerParams[i]);
            Assert.False(float.IsNaN(d) || float.IsInfinity(d), $"Non-finite sparse difference at parameter {i}.");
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

        // 2a. Supervised IInputOutputDataLoader KD path via InMemoryDataLoader: verify 1 student forward per batch under Eager.
        var (studentStream, hiddenStream) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 56);
        var optStream = CreateMatchedAdamW(studentStream, lr: 0.02, maxIterations: 2);
        var loader = new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y);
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

        Assert.True(teacherHidden.EvalModeForwardCount >= 4, "Expected teacher to execute multiple batch forwards.");
        Assert.Equal(teacherHidden.EvalModeForwardCount, hiddenStream.TrainingModeForwardCount);
        Assert.True(hiddenStream.EvalModeForwardCount <= 1,
            $"Expected at most 1 post-build Predict call across {teacherHidden.EvalModeForwardCount} supervised loader KD batches, got {hiddenStream.EvalModeForwardCount}.");

        // 2b. Genuine IStreamingDataLoader KD path (CreateStreamingDistillationStep): verify stream consumption,
        //     streaming batch callbacks, and exact 1:1 student forward per batch without duplicate Predict calls.
        var (studentTrueStream, hiddenTrueStream) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 78);
        var optTrueStream = CreateMatchedAdamW(studentTrueStream, lr: 0.02, maxIterations: 2);
        var trueStreamingLoader = new CountingStreamingTensorDataLoader(x, y, batchSize: batchSize);
        var kdTrueStream = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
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
        var streamingEpochLosses = new List<float>();

        teacherHidden.ResetCounts();
        hiddenTrueStream.ResetCounts();
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(studentTrueStream)
            .ConfigureOptimizer(optTrueStream)
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kdTrueStream)
            .ConfigureTrainingCallback(progress =>
            {
                streamingEpochLosses.Add(progress.Loss);
                return true;
            })
            .ConfigureDataLoader(trueStreamingLoader)
            .BuildAsync();

        Assert.Equal(rows * 2, trueStreamingLoader.SamplesReadCount);
        Assert.Equal(2, streamingEpochLosses.Count);
        Assert.All(streamingEpochLosses, l => Assert.False(float.IsNaN(l) || float.IsInfinity(l)));
        Assert.Equal((rows / batchSize) * 2, teacherHidden.EvalModeForwardCount);
        Assert.Equal(teacherHidden.EvalModeForwardCount, hiddenTrueStream.TrainingModeForwardCount);
        Assert.True(hiddenTrueStream.EvalModeForwardCount <= 1,
            $"Expected at most 1 post-build Predict call across {teacherHidden.EvalModeForwardCount} true streaming KD batches, got {hiddenTrueStream.EvalModeForwardCount}.");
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
        bool expectedEngineMethods = typeof(IEngine).GetMethod("TensorDistillationKlCrossEntropy") is not null;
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
        var liveKlGrad2D = liveKlGrads[student3D].Reshape(new[] { rows, cols });
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                float diff = (float)Math.Abs(liveKlGrad2D[r, c] - expectedKlGrad[r, c]);
                Assert.False(float.IsNaN(diff) || float.IsInfinity(diff), $"Non-finite live 3D KL grad diff at [{r},{c}].");
                Assert.True(diff < 2e-5f,
                    $"Live engine 3D KL gradient mismatch at [{r},{c}]: actual={liveKlGrad2D[r, c]:F7}, expected={expectedKlGrad[r, c]:F7}");
            }
        }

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
                float diff = (float)Math.Abs(liveGrad2D[r, c] - expectedSparseGrad[r, c]);
                Assert.False(float.IsNaN(diff) || float.IsInfinity(diff), $"Non-finite live 3D Sparse grad diff at [{r},{c}].");
                Assert.True(diff < 2e-5f,
                    $"Live engine 3D Sparse Top-K grad mismatch at [{r},{c}]: actual={liveGrad2D[r, c]:F7}, expected={expectedSparseGrad[r, c]:F7}");
            }
        }
    }

    private sealed class CountingStreamingTensorDataLoader : StreamingDataLoaderBase<float, Tensor<float>, Tensor<float>>
    {
        private readonly Tensor<float> _features;
        private readonly Tensor<float> _labels;
        private int _samplesRead;

        public int SamplesReadCount => _samplesRead;

        public override string Name => "CountingStreamingTensorDataLoader";

        public override int SampleCount => _features.Shape[0];

        public CountingStreamingTensorDataLoader(Tensor<float> features, Tensor<float> labels, int batchSize)
            : base(batchSize, prefetchCount: 1, numWorkers: 1)
        {
            _features = features;
            _labels = labels;
        }

        protected override Task LoadDataCoreAsync(CancellationToken cancellationToken) => Task.CompletedTask;

        protected override void UnloadDataCore()
        {
        }

        protected override Task<(Tensor<float> Input, Tensor<float> Output)> ReadSampleAsync(
            int index,
            CancellationToken cancellationToken = default)
        {
            Interlocked.Increment(ref _samplesRead);
            int colsX = _features.Shape[1];
            int colsY = _labels.Shape[1];
            var sampleX = new Tensor<float>(new[] { colsX });
            var sampleY = new Tensor<float>(new[] { colsY });
            for (int c = 0; c < colsX; c++) sampleX[c] = _features[index, c];
            for (int c = 0; c < colsY; c++) sampleY[c] = _labels[index, c];
            return Task.FromResult((sampleX, sampleY));
        }
    }

    private sealed class PenaltyDistillationLoss : DistillationLoss<double>
    {
        private readonly double _penaltyScale;

        public PenaltyDistillationLoss(double penaltyScale, double temperature = 2.0, double alpha = 0.3)
            : base(temperature, alpha)
        {
            _penaltyScale = penaltyScale;
        }

        public override double ComputeLoss(
            Matrix<double> studentBatchOutput,
            Matrix<double> teacherBatchOutput,
            Matrix<double>? trueLabelsBatch = null)
        {
            return base.ComputeLoss(studentBatchOutput, teacherBatchOutput, trueLabelsBatch)
                + _penaltyScale * studentBatchOutput[0, 0];
        }

        public override Matrix<double> ComputeGradient(
            Matrix<double> studentBatchOutput,
            Matrix<double> teacherBatchOutput,
            Matrix<double>? trueLabelsBatch = null)
        {
            var grad = base.ComputeGradient(studentBatchOutput, teacherBatchOutput, trueLabelsBatch);
            grad[0, 0] += _penaltyScale;
            return grad;
        }
    }

    private sealed class MagnitudeStressMatrixStrategy<T> : DistillationStrategyBase<T>
    {
        private readonly T _fixedLoss;

        public Matrix<T>? LastReceivedLabels { get; private set; }

        public MagnitudeStressMatrixStrategy(T fixedLoss)
            : base(temperature: 2.0, alpha: 0.5)
        {
            _fixedLoss = fixedLoss;
        }

        public override T ComputeLoss(
            Matrix<T> studentBatchOutput,
            Matrix<T> teacherBatchOutput,
            Matrix<T>? trueLabelsBatch = null)
        {
            ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
            ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);
            LastReceivedLabels = trueLabelsBatch;
            return _fixedLoss;
        }

        public override Matrix<T> ComputeGradient(
            Matrix<T> studentBatchOutput,
            Matrix<T> teacherBatchOutput,
            Matrix<T>? trueLabelsBatch = null)
        {
            var grad = new Matrix<T>(studentBatchOutput.Rows, studentBatchOutput.Columns);
            for (int r = 0; r < grad.Rows; r++)
            {
                for (int c = 0; c < grad.Columns; c++)
                {
                    grad[r, c] = NumOps.One;
                }
            }
            return grad;
        }
    }

    private class BaseInheritedCustomEngine : CpuEngine
    {
        public int InheritedKlCalls { get; private set; }

        public Tensor<T> TensorDistillationKlCrossEntropy<T>(
            Tensor<T> studentLogits,
            Tensor<T> teacherLogits,
            Tensor<T>? trueTargets = null,
            Tensor<int>? trueTargetIndices = null,
            double temperature = 1.0,
            double alpha = 0.0)
        {
            InheritedKlCalls++;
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
    }

    private sealed class DerivedShadowingCustomEngine : BaseInheritedCustomEngine
    {
        public int TensorDistillationKlCrossEntropy<T>(int a, int b, int c, int d, int e, int f)
            => a + b + c + d + e + f;
    }

    private sealed class IncompatibleSignatureCustomEngine : CpuEngine
    {
        public int TensorDistillationKlCrossEntropy<T>(int a, int b, int c, int d, int e, int f)
            => a + b + c + d + e + f;
    }

    private sealed class CapturingTraceListener : TraceListener
    {
        public List<string> Messages { get; } = new();

        public override void Write(string? message)
        {
            if (message is not null) Messages.Add(message);
        }

        public override void WriteLine(string? message)
        {
            if (message is not null) Messages.Add(message);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ResolveTeacherForward_RestoresCallerTeacherTrainingModeAfterBuildAndAfterFailure(bool eagerMode)
    {
        const int rows = 4;
        const int inputDim = 6;
        const int hiddenDim = 8;
        const int numClasses = 4;

        var x = new Tensor<float>(new[] { rows, inputDim });
        var y = new Tensor<float>(new[] { rows, numClasses });
        for (int r = 0; r < rows; r++)
        {
            y[r, r % numClasses] = 1.0f;
            for (int d = 0; d < inputDim; d++) x[r, d] = 0.1f * (r + d + 1);
        }

        var (teacher, teacherHidden) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 11);
        var (student, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses, seed: 22);
        var opt = CreateMatchedAdamW(student, lr: 0.01, maxIterations: 1);

        teacher.SetTrainingMode(true);
        teacherHidden.ResetCounts();
        Assert.True(teacher.IsTrainingMode);

        var kdOptions = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = teacher,
            Temperature = 2.0,
            Alpha = 0.3,
            BatchSize = 2,
            Epochs = 1,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
        };

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(opt)
            .ConfigureDataSplitter(new PreSplitTestDataSplitter(x, y))
            .ConfigureKnowledgeDistillation(kdOptions);
        if (eagerMode)
        {
            builder = builder.ConfigureCompilation(CompilationOptions.Eager);
        }

        _ = await builder.BuildAsync(x, y);

        Assert.True(teacher.IsTrainingMode, "Expected frozen teacher IsTrainingMode=true to be restored after KD BuildAsync.");
        Assert.Equal(0, teacherHidden.TrainingModeForwardCount);
        Assert.True(teacherHidden.EvalModeForwardCount > 0);

        // Also verify restoration when a batch throws mid-distillation (mismatched student class width).
        var (badStudent, _) = CreateSeededStudentWithCounter(inputDim, hiddenDim, numClasses + 2, seed: 33);
        var badOpt = CreateMatchedAdamW(badStudent, lr: 0.01, maxIterations: 1);
        var badBuilder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(badStudent)
            .ConfigureOptimizer(badOpt)
            .ConfigureDataSplitter(new PreSplitTestDataSplitter(x, new Tensor<float>(new[] { rows, numClasses + 2 })))
            .ConfigureKnowledgeDistillation(kdOptions);
        if (eagerMode)
        {
            badBuilder = badBuilder.ConfigureCompilation(CompilationOptions.Eager);
        }

        await Assert.ThrowsAnyAsync<Exception>(() => badBuilder.BuildAsync(x, new Tensor<float>(new[] { rows, numClasses + 2 })));
        Assert.True(teacher.IsTrainingMode, "Expected frozen teacher IsTrainingMode=true to be restored when KD throws.");
    }

    [Fact]
    public void DerivedStrategies_DefaultToMatrixOverridesAndHonorCustomPenalty()
    {
        var baseLoss = new DistillationLoss<double>(temperature: 2.0, alpha: 0.3);
        var derivedLoss = new PenaltyDistillationLoss(penaltyScale: 5.0, temperature: 2.0, alpha: 0.3);

        Assert.True(baseLoss.SupportsTensorExecution);
        Assert.False(derivedLoss.SupportsTensorExecution);

        var student = new Tensor<double>(new double[] { 2.0, -1.0 }, new[] { 1, 2 });
        var teacher = new Tensor<double>(new double[] { 0.5, 0.25 }, new[] { 1, 2 });
        var baseAdapter = new DistillationLossAdapter<double>(baseLoss);
        var derivedAdapter = new DistillationLossAdapter<double>(derivedLoss);

        double matrixBaseVal = baseLoss.ComputeLoss(student.ToMatrix(), teacher.ToMatrix());
        double baseVal = baseAdapter.CalculateBatchLoss(student, teacher);
        double derivedVal = derivedAdapter.CalculateBatchLoss(student, teacher);
        Assert.True(Math.Abs((derivedVal - matrixBaseVal) - 10.0) < 1e-12,
            $"Expected exact derived penalty +10.0 over Matrix base loss, got delta={derivedVal - matrixBaseVal:F12}");
        Assert.True(Math.Abs((derivedVal - baseVal) - 10.0) < 1e-7,
            $"Expected derived penalty +10.0 over Tensor base adapter loss within KL epsilon, got delta={derivedVal - baseVal:F9}");

        Tensor<double> tapeLoss;
        IReadOnlyDictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            tapeLoss = derivedAdapter.ComputeTapeLoss(student, teacher);
            grads = tape.ComputeGradients(tapeLoss, new[] { student });
        }
        Assert.True(Math.Abs(tapeLoss.GetFlat(0) - derivedVal) < 1e-9);
        var baseGrad = baseLoss.ComputeGradient(student.ToMatrix(), teacher.ToMatrix());
        Assert.True(Math.Abs((grads[student][0, 0] - baseGrad[0, 0]) - 5.0) < 1e-9);
    }

    [Fact]
    public void ExtremeSubfloatTemperatureAndLargeCosineRows_RemainFiniteViaWidePrecision()
    {
        var student = new Matrix<float>(1, 2);
        student[0, 0] = 0f;
        student[0, 1] = float.Epsilon;
        var teacher = new Matrix<float>(1, 2);
        var labels = new Matrix<float>(1, 2);
        labels[0, 1] = 1f;

        var tinyTempHard = new DistillationLoss<float>(temperature: 1e-46, alpha: 1.0);
        float hardLoss = tinyTempHard.ComputeLoss(student, teacher, labels);
        var hardGrad = tinyTempHard.ComputeGradient(student, teacher, labels);
        Assert.False(float.IsNaN(hardLoss) || float.IsInfinity(hardLoss));
        Assert.False(float.IsNaN(hardGrad[0, 0]) || float.IsNaN(hardGrad[0, 1]));

        var tinyTempMixed = new DistillationLoss<float>(temperature: 1e-46, alpha: 0.3);
        float mixedLoss = tinyTempMixed.ComputeLoss(student, teacher, labels);
        var mixedGrad = tinyTempMixed.ComputeGradient(student, teacher, labels);
        Assert.False(float.IsNaN(mixedLoss) || float.IsInfinity(mixedLoss));
        Assert.False(float.IsNaN(mixedGrad[0, 0]) || float.IsInfinity(mixedGrad[0, 0]));
        Assert.False(float.IsNaN(mixedGrad[0, 1]) || float.IsInfinity(mixedGrad[0, 1]));

        var helperSoft = DistillationHelper<float>.SoftmaxRows(student, temperature: 1e-46);
        Assert.False(float.IsNaN(helperSoft[0, 0]) || float.IsNaN(helperSoft[0, 1]));

        var rowA = new Tensor<float>(new float[] { 1e20f }, new[] { 1, 1 });
        var rowB = new Tensor<float>(new float[] { 1f }, new[] { 1, 1 });
        var cos = DistillationHelper<float>.CosineSimilarityMatrix(rowA, rowB);
        Assert.True(Math.Abs(cos[0, 0] - 1.0f) < 1e-6f, $"Expected cosine 1.0f for [1e20f] vs [1f], got {cos[0, 0]}");
    }

    [Fact]
    public void AdapterPreparedSlotScope_AndPreExtractedTeacherWidthValidation_EnforceInvariants()
    {
        var (net, _) = CreateSeededStudentWithCounter(inputDim: 4, hiddenDim: 6, numClasses: 3, seed: 77);
        var opt = CreateMatchedAdamW(net, lr: 0.01, maxIterations: 2);
        var adapter = new DistillationLossAdapter<float>(new DistillationLoss<float>(temperature: 2.0, alpha: 0.8));

        var x = new Tensor<float>(new float[] { 0.2f, -0.1f, 0.4f, 0.3f }, new[] { 1, 4 });
        var teacher = new Tensor<float>(new float[] { 1.0f, -0.5f, 0.2f }, new[] { 1, 3 });
        adapter.CurrentTrueLabelIndices = new Tensor<int>(new[] { 0 }, new[] { 1 });

        using (TensorCodecOptions.Push(new TensorCodecOptions { EnableCompilation = true }))
        {
            _ = net.TrainDistillationBatch(x, teacher, adapter, opt);
        }

        // Outside TrainDistillationBatch, changing CurrentTrueLabelIndices to class 1 must take effect immediately on ComputeTapeLoss.
        var studentOut = new Tensor<float>(new float[] { 3.0f, -2.0f, 0.0f }, new[] { 1, 3 });
        adapter.CurrentTrueLabelIndices = new Tensor<int>(new[] { 1 }, new[] { 1 });
        float tapeLossClass1 = adapter.ComputeTapeLoss(studentOut, teacher).GetFlat(0);
        float batchLossClass1 = adapter.CalculateBatchLoss(studentOut, teacher);
        Assert.True(Math.Abs(tapeLossClass1 - batchLossClass1) < 1e-6f,
            $"Direct ComputeTapeLoss ({tapeLossClass1:F7}) disagreed with CalculateBatchLoss ({batchLossClass1:F7}) after step scope exited.");

        // Mismatched pre-extracted teacher outputClasses (2 vs student 3) must throw on both ComputeTapeLoss and CalculateBatchLoss.
        var sparseAdapter = new DistillationLossAdapter<float>(
            new SparseTopKTailBucketDistillationStrategy<float>(topK: 1, temperature: 2.0, alpha: 0.0));
        sparseAdapter.SetPreExtractedSparseTeacherTargets(new Tensor<int>(new[] { 0 }, new[] { 1, 1 }), outputClasses: 2);
        var compactProbs = new Tensor<float>(new float[] { 0.7f }, new[] { 1, 1 });
        Assert.Throws<ArgumentException>(() => sparseAdapter.ComputeTapeLoss(studentOut, compactProbs));
        Assert.Throws<ArgumentException>(() => sparseAdapter.CalculateBatchLoss(studentOut, compactProbs));
    }

    [Fact]
    public void MatrixFallback_PreservesScalarLossWithoutCancellationKeepsOneClassIndicesAndValidatesTeacherAxis()
    {
        // 1. Double 2^54 surrogate cancellation check on DistillationStrategyBase.ComputeLossTensor & DistillationLossAdapter.ComputeTapeLoss
        var stressDouble = new MagnitudeStressMatrixStrategy<double>(fixedLoss: 1.0);
        var hugeDoubleStu = new Tensor<double>(new double[] { Math.Pow(2.0, 54) }, new[] { 1, 1 });
        var zeroDoubleTea = new Tensor<double>(new double[] { 0.0 }, new[] { 1, 1 });
        var oneClassIdx = new Tensor<int>(new[] { 0 }, new[] { 1 });

        Tensor<double> strategyLossD;
        IReadOnlyDictionary<Tensor<double>, Tensor<double>> gradsD;
        using (var tape = new GradientTape<double>())
        {
            strategyLossD = stressDouble.ComputeLossTensor(hugeDoubleStu, zeroDoubleTea, trueLabelsBatch: null, trueLabelIndices: oneClassIdx);
            gradsD = tape.ComputeGradients(strategyLossD, new[] { hugeDoubleStu });
        }
        Assert.Equal(1.0, strategyLossD.GetFlat(0));
        Assert.Equal(1.0, gradsD[hugeDoubleStu][0, 0]);
        Assert.NotNull(stressDouble.LastReceivedLabels);
        Assert.Equal(1, stressDouble.LastReceivedLabels.Rows);
        Assert.Equal(1, stressDouble.LastReceivedLabels.Columns);
        Assert.Equal(1.0, stressDouble.LastReceivedLabels[0, 0]);

        // 2. Float 1e8f surrogate cancellation check on DistillationLossAdapter.ComputeTapeLoss
        var stressFloat = new MagnitudeStressMatrixStrategy<float>(fixedLoss: 1.0f);
        var floatAdapter = new DistillationLossAdapter<float>(stressFloat)
        {
            CurrentTrueLabelIndices = oneClassIdx,
        };
        var hugeFloatStu = new Tensor<float>(new float[] { 100_000_000f }, new[] { 1, 1 });
        var zeroFloatTea = new Tensor<float>(new float[] { 0f }, new[] { 1, 1 });
        Tensor<float> adapterLossF;
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> gradsF;
        using (var tape = new GradientTape<float>())
        {
            adapterLossF = floatAdapter.ComputeTapeLoss(hugeFloatStu, zeroFloatTea);
            gradsF = tape.ComputeGradients(adapterLossF, new[] { hugeFloatStu });
        }
        Assert.Equal(1.0f, adapterLossF.GetFlat(0));
        Assert.Equal(1.0f, gradsF[hugeFloatStu][0, 0]);
        Assert.NotNull(stressFloat.LastReceivedLabels);
        Assert.Equal(1.0f, stressFloat.LastReceivedLabels[0, 0]);

        // 3. Reject [2, 3] student vs [3, 2] teacher, while allowing equivalent [2, 1, 3] vs [2, 3]
        var stu2x3 = new Tensor<double>(new double[6], new[] { 2, 3 });
        var tea3x2 = new Tensor<double>(new double[6], new[] { 3, 2 });
        Assert.Throws<ArgumentException>(() => stressDouble.ComputeLossTensor(stu2x3, tea3x2));

        var stu2x1x3 = new Tensor<double>(new double[6], new[] { 2, 1, 3 });
        var tea2x3 = new Tensor<double>(new double[6], new[] { 2, 3 });
        Assert.Equal(1.0, stressDouble.ComputeLossTensor(stu2x1x3, tea2x3).GetFlat(0));
    }

    [Fact]
    public void EngineBridge_TargetPrecedenceGraphCaptureHalfGradientsAndInheritedCustomBinding()
    {
        // 1. Both trueTargets=[1, 0] and trueTargetIndices=[1] supplied: fused and fallback must select the same class (index 1).
        var stu = new Tensor<float>(new float[] { 2.0f, -1.0f }, new[] { 1, 2 });
        var tea = new Tensor<float>(new float[] { 0.0f, 0.0f }, new[] { 1, 2 });
        var denseClass0 = new Tensor<float>(new float[] { 1.0f, 0.0f }, new[] { 1, 2 });
        var indexClass1 = new Tensor<int>(new[] { 1 }, new[] { 1 });

        var mockEngine = new MockFusedDistillationEngine();
        float fusedLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            mockEngine, stu, tea, trueTargets: denseClass0, trueTargetIndices: indexClass1, temperature: 2.0, alpha: 1.0).GetFlat(0);
        float fallbackLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropyFallback(
            new CpuEngine(), stu, tea, trueTargets: denseClass0, trueTargetIndices: indexClass1,
            rows: 1, cols: 2, temperature: 2.0, effectiveAlpha: 1.0, hasLabels: true).GetFlat(0);
        float indexOnlyLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropyFallback(
            new CpuEngine(), stu, tea, trueTargets: null, trueTargetIndices: indexClass1,
            rows: 1, cols: 2, temperature: 2.0, effectiveAlpha: 1.0, hasLabels: true).GetFlat(0);

        Assert.True(Math.Abs(fusedLoss - fallbackLoss) < 1e-6f,
            $"Fused loss ({fusedLoss:F7}) disagreed with fallback loss ({fallbackLoss:F7}) when both targets supplied.");
        Assert.True(Math.Abs(fusedLoss - indexOnlyLoss) < 1e-6f);

        // 2. Sole Tensor<float> 1D class index [1] during GraphMode capture must preserve hard cross-entropy (not drop to 0).
        var soleFloatIndex = new Tensor<float>(new float[] { 1.0f }, new[] { 1 });
        ICompiledPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            var graphLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
                mockEngine, stu, tea, trueTargets: soleFloatIndex, trueTargetIndices: null, temperature: 2.0, alpha: 1.0);
            plan = scope.CompileInference(graphLoss);
        }
        float replayedGraphLoss = plan.Execute().GetFlat(0);
        plan.Dispose();
        Assert.True(Math.Abs(replayedGraphLoss - indexOnlyLoss) < 1e-6f,
            $"GraphMode capture dropped sole Tensor<float> class index: got {replayedGraphLoss:F7}, expected {indexOnlyLoss:F7}");

        // 3. Half student gradient preserved across precision widening for both DistillationLoss<Half> and LayerwiseDistillationCreditRule<Half>.
        var halfOps = MathHelper.GetNumericOperations<Half>();
        var halfStu = new Tensor<Half>(new[] { halfOps.One, halfOps.Zero }, new[] { 1, 2 });
        var halfTea = new Tensor<Half>(new[] { halfOps.Zero, halfOps.One }, new[] { 1, 2 });
        var halfKd = new DistillationLoss<Half>(temperature: 2.0, alpha: 0.0);

        IReadOnlyDictionary<Tensor<Half>, Tensor<Half>> halfGrads;
        using (var halfTape = new GradientTape<Half>())
        {
            var halfLoss = halfKd.ComputeLossTensor(halfStu, halfTea);
            halfGrads = halfTape.ComputeGradients(halfLoss, new[] { halfStu });
        }
        Assert.True(halfGrads.ContainsKey(halfStu), "Expected non-missing Half student gradient from DistillationLoss<Half>.");
        Assert.True(Math.Abs(halfOps.ToDouble(halfGrads[halfStu][0, 0])) > 1e-2,
            $"Expected non-zero Half student gradient [0,0], got {halfOps.ToDouble(halfGrads[halfStu][0, 0])}");
        Assert.True(Math.Abs(halfOps.ToDouble(halfGrads[halfStu][0, 1])) > 1e-2,
            $"Expected non-zero Half student gradient [0,1], got {halfOps.ToDouble(halfGrads[halfStu][0, 1])}");

        var halfRule = new LayerwiseDistillationCreditRule<Half>(
            teacherHidden: _ => new[] { new Tensor<Half>(new[] { 1, 2 }) },
            teacherLogits: _ => halfTea,
            kdAlpha: 1.0,
            temperature: 2.0);
        var halfStep = new LocalObjectiveStep<Half>(
            input: new Tensor<Half>(new[] { 1, 2 }),
            target: halfTea,
            engine: AiDotNetEngine.Current,
            readout: x => x,
            loss: (p, _) => new Tensor<Half>(Array.Empty<int>(), new Vector<Half>(new[] { halfOps.Zero })),
            hiddenLayerCount: 1);
        IReadOnlyDictionary<Tensor<Half>, Tensor<Half>> halfRuleGrads;
        using (var halfTape = new GradientTape<Half>())
        {
            var obj = halfRule.BuildOutputObjective(halfStep, halfStu, new Tensor<Half>(Array.Empty<int>(), new Vector<Half>(new[] { halfOps.Zero })));
            Assert.NotNull(obj);
            halfRuleGrads = halfTape.ComputeGradients(obj, new[] { halfStu });
        }
        Assert.True(Math.Abs(halfOps.ToDouble(halfRuleGrads[halfStu][0, 0])) > 1e-2,
            "Expected non-zero Half gradient from LayerwiseDistillationCreditRule.BuildOutputObjective.");

        // 4. Custom engine with shadowing incompatible DeclaredOnly overload still binds inherited compatible method,
        //    and an engine with only an incompatible signature emits TraceWarning once and falls back cleanly.
        var derivedEngine = new DerivedShadowingCustomEngine();
        _ = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(derivedEngine, stu, tea, temperature: 2.0, alpha: 0.0);
        Assert.Equal(1, derivedEngine.InheritedKlCalls);

        var listener = new CapturingTraceListener();
        Trace.Listeners.Add(listener);
        try
        {
            var badEngine = new IncompatibleSignatureCustomEngine();
            float badFallback = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(badEngine, stu, tea, temperature: 2.0, alpha: 0.0).GetFlat(0);
            Assert.False(float.IsNaN(badFallback));
            Assert.Contains(listener.Messages, m => m.Contains("IncompatibleSignatureCustomEngine.TensorDistillationKlCrossEntropy"));
        }
        finally
        {
            Trace.Listeners.Remove(listener);
        }
    }

    [Fact]
    public void HybridStrategy_ClonesConfiguredArraysAndResolvesChildLabelsWhenOuterAlphaIsZero()
    {
        var childTensor = new DistillationLoss<float>(temperature: 2.0, alpha: 1.0);
        var inputEntries = new (IDistillationStrategy<float> Strategy, double Weight)[]
        {
            (childTensor, 1.0),
        };
        var hybrid = new HybridDistillationStrategy<float>(inputEntries, temperature: 2.0, alpha: 0.0);
        Assert.True(hybrid.SupportsTensorExecution);

        // Mutating caller's input array and GetStrategies() return array must not corrupt hybrid's internal strategies.
        inputEntries[0] = (new MagnitudeStressMatrixStrategy<float>(99f), 1.0);
        var exported = hybrid.GetStrategies();
        exported[0] = (new MagnitudeStressMatrixStrategy<float>(99f), 1.0);

        var uniformStu = new Tensor<float>(new float[] { 0f, 0f }, new[] { 1, 2 });
        var uniformTea = new Tensor<float>(new float[] { 0f, 0f }, new[] { 1, 2 });
        var adapter = new DistillationLossAdapter<float>(hybrid)
        {
            CurrentTrueLabelIndices = new Tensor<int>(new[] { 1 }, new[] { 1 }),
        };

        Tensor<float> loss;
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> grads;
        using (var tape = new GradientTape<float>())
        {
            loss = adapter.ComputeTapeLoss(uniformStu, uniformTea);
            grads = tape.ComputeGradients(loss, new[] { uniformStu });
        }

        float expectedCe = (float)Math.Log(2.0);
        Assert.True(Math.Abs(loss.GetFlat(0) - expectedCe) < 1e-5f,
            $"Expected child Alpha=1 hard CE {expectedCe:F6} despite outer Alpha=0, got {loss.GetFlat(0):F6}");
        Assert.True(Math.Abs(grads[uniformStu][0, 0] - 0.5f) < 1e-5f);
        Assert.True(Math.Abs(grads[uniformStu][0, 1] + 0.5f) < 1e-5f);
    }

    [Fact]
    public void SparseTopKTailAndLayerwiseCredit_ValidateInputsHandleExtremeLogitsAndPreserveReadoutScale()
    {
        var sparseF = new SparseTopKTailBucketDistillationStrategy<float>(topK: 1, temperature: 1.0, alpha: 0.0);

        // 1. Mismatched teacher (2 classes) vs student (3 classes) with TopK=1 must throw before extraction.
        var stu3 = new Tensor<float>(new float[] { 0.1f, 0.2f, 0.3f }, new[] { 1, 3 });
        var tea2 = new Tensor<float>(new float[] { 1.0f, -1.0f }, new[] { 1, 2 });
        Assert.Throws<ArgumentException>(() => sparseF.ComputeLossTensor(stu3, tea2));

        // 2. Duplicate sparse indices [0, 0] on raw public ComputeLossFromSparseTargetsTensor must throw unconditionally,
        //    and raw public call inside GraphMode must throw InvalidOperationException.
        var sparse2 = new SparseTopKTailBucketDistillationStrategy<float>(topK: 2, temperature: 2.0, alpha: 0.0);
        var dupProbs = new Tensor<float>(new float[] { 0.3f, 0.2f }, new[] { 1, 2 });
        var dupIdx = new Tensor<int>(new[] { 0, 0 }, new[] { 1, 2 });
        Assert.Throws<ArgumentException>(() => sparse2.ComputeLossFromSparseTargetsTensor(stu3, dupProbs, dupIdx));

        var validProbs = new Tensor<float>(new float[] { 0.3f, 0.2f }, new[] { 1, 2 });
        var validIdx = new Tensor<int>(new[] { 0, 1 }, new[] { 1, 2 });
        using (var scope = GraphMode.Enable())
        {
            Assert.Throws<InvalidOperationException>(() =>
                sparse2.ComputeLossFromSparseTargetsTensor(stu3, validProbs, validIdx));
        }

        // 3. Extreme finite float logits [float.MaxValue, -float.MaxValue] with TopK=[0], prob=[0.75], T=1 -> finite [0.25, -0.25] gradient.
        var extremeStu = new Matrix<float>(1, 2);
        extremeStu[0, 0] = float.MaxValue;
        extremeStu[0, 1] = -float.MaxValue;
        var topIdx0 = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });
        var topProb075 = new Matrix<float>(1, 1);
        topProb075[0, 0] = 0.75f;

        var extremeGrad = sparseF.ComputeGradientFromSparseTargets(extremeStu, topIdx0, topProb075);
        Assert.False(float.IsNaN(extremeGrad[0, 0]) || float.IsInfinity(extremeGrad[0, 0]));
        Assert.False(float.IsNaN(extremeGrad[0, 1]) || float.IsInfinity(extremeGrad[0, 1]));
        Assert.True(Math.Abs(extremeGrad[0, 0] - 0.25f) < 1e-5f, $"Expected +0.25f grad[0,0], got {extremeGrad[0, 0]}");
        Assert.True(Math.Abs(extremeGrad[0, 1] + 0.25f) < 1e-5f, $"Expected -0.25f grad[0,1], got {extremeGrad[0, 1]}");

        // 4. Half sparse probabilities [1, 2^-22] accepted by both ComputeLossFromSparseTargets and ComputeGradientFromSparseTargets.
        var halfOps = MathHelper.GetNumericOperations<Half>();
        var sparseHalf = new SparseTopKTailBucketDistillationStrategy<Half>(topK: 2, temperature: 1.0, alpha: 0.0);
        var halfStuMat = new Matrix<Half>(1, 3);
        var halfIdx = new Tensor<int>(new[] { 0, 1 }, new[] { 1, 2 });
        var halfProbsMat = new Matrix<Half>(1, 2);
        halfProbsMat[0, 0] = halfOps.One;
        halfProbsMat[0, 1] = halfOps.FromDouble(Math.Pow(2.0, -22));

        Half halfLossVal = sparseHalf.ComputeLossFromSparseTargets(halfStuMat, halfIdx, halfProbsMat);
        var halfGradMat = sparseHalf.ComputeGradientFromSparseTargets(halfStuMat, halfIdx, halfProbsMat);
        Assert.False(halfOps.IsNaN(halfLossVal));
        Assert.False(halfOps.IsNaN(halfGradMat[0, 0]));

        // 5. LayerwiseDistillationCreditRule.BuildOutputObjective preserves cross-entropy scalar scale (4 * log(2) for uniform 2-class at T=2, kdAlpha=1).
        var uniformPredD = new Tensor<double>(new double[] { 0.0, 0.0 }, new[] { 1, 2 });
        var uniformTeaD = new Tensor<double>(new double[] { 0.0, 0.0 }, new[] { 1, 2 });
        var creditRuleD = new LayerwiseDistillationCreditRule<double>(
            teacherHidden: _ => new[] { new Tensor<double>(new[] { 1, 2 }) },
            teacherLogits: _ => uniformTeaD,
            kdAlpha: 1.0,
            temperature: 2.0);
        var stepD = new LocalObjectiveStep<double>(
            input: new Tensor<double>(new[] { 1, 2 }),
            target: uniformTeaD,
            engine: AiDotNetEngine.Current,
            readout: x => x,
            loss: (p, _) => new Tensor<double>(Array.Empty<int>(), new Vector<double>(new[] { 0.0 })),
            hiddenLayerCount: 1);
        var zeroDefaultLoss = new Tensor<double>(Array.Empty<int>(), new Vector<double>(new[] { 0.0 }));
        var readoutObj = creditRuleD.BuildOutputObjective(stepD, uniformPredD, zeroDefaultLoss);
        Assert.NotNull(readoutObj);
        double expectedReadoutScale = 4.0 * Math.Log(2.0);
        Assert.True(Math.Abs(readoutObj.GetFlat(0) - expectedReadoutScale) < 1e-9,
            $"Expected LayerwiseDistillationCreditRule readout objective {expectedReadoutScale:F9}, got {readoutObj.GetFlat(0):F9}");
    }
}
