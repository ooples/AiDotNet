using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave2HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave2HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // net471 lacks GC.GetAllocatedBytesForCurrentThread: the allocation column reads 0 (unavailable) there.
    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
    }

    // Process-wide counter for the streaming workload, which crosses await and runs on worker threads, so a
    // thread-local counter would miss most of its allocations. net471 lacks GC.GetTotalAllocatedBytes: reads 0.
    private static long GetProcessAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetTotalAllocatedBytes(precise: false);
#else
        return 0;
#endif
    }

    private sealed class TestClassificationLoss<T> : LossFunctionBase<T>
    {
        public override T CalculateLoss(Vector<T> predicted, Vector<T> actual) => NumOps.Zero;
        public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
            => Engine.ReduceSum(EnsureTargetMatchesPredicted(predicted, target), Enumerable.Range(0, predicted.Shape.Length).ToArray(), keepDims: false);

        public Tensor<T> InvokeEnsureTargetMatchesPredicted(Tensor<T> predicted, Tensor<T> target)
            => EnsureTargetMatchesPredicted(predicted, target);

        public void InvokeValidateIndexTargetOutsidePlan(Tensor<T> target)
            => ValidateIndexTargetOutsidePlan(target);
    }

    private sealed class TestCubicActivation<T> : ActivationFunctionBase<T>
    {
        protected override bool SupportsScalarOperations() => true;

        public override T Activate(T input)
        {
            T sq = NumOps.Multiply(input, input);
            return NumOps.Multiply(sq, input);
        }

        public override T Derivative(T input)
        {
            T three = NumOps.FromDouble(3.0);
            return NumOps.Multiply(three, NumOps.Multiply(input, input));
        }
    }

    private sealed class TestInMemoryLoader : InputOutputDataLoaderBase<float, int[], int[]>
    {
        private int _count;

        public TestInMemoryLoader(int count, int batchSize = 32) : base(batchSize)
        {
            _count = count;
        }

        public override string Name => "TestInMemory";
        public override int TotalCount => _count;
        public override int FeatureCount => 1;
        public override int OutputDimension => 1;

        protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
        {
            LoadedFeatures = new int[_count];
            LoadedLabels = new int[_count];
            InitializeIndices(_count);
            return Task.CompletedTask;
        }

        protected override void UnloadDataCore()
        {
            LoadedFeatures = null;
            LoadedLabels = null;
            Indices = null;
        }

        protected override (int[] Features, int[] Labels) ExtractBatch(int[] indices)
            => (indices, indices);

        public override (IInputOutputDataLoader<float, int[], int[]> Train,
            IInputOutputDataLoader<float, int[], int[]> Validation,
            IInputOutputDataLoader<float, int[], int[]> Test) Split(
            double trainRatio = 0.7, double validationRatio = 0.15, int? seed = null)
            => throw new NotSupportedException();
    }

    private sealed class TestStreamingLoader : StreamingDataLoaderBase<float, int, int>
    {
        private readonly int _count;

        public TestStreamingLoader(int count, int batchSize = 32, int prefetchCount = 2, int numWorkers = 4)
            : base(batchSize, prefetchCount, numWorkers)
        {
            _count = count;
        }

        public override string Name => "TestStreaming";
        public override int SampleCount => _count;

        protected override Task<(int Input, int Output)> ReadSampleAsync(int index, CancellationToken cancellationToken = default)
            => Task.FromResult((index, index * 2));
    }

    private sealed class TestEarlyStopOptimizer : OptimizerBase<double, Matrix<double>, Vector<double>>
    {
        public TestEarlyStopOptimizer(OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> options)
            : base(null, options)
        {
        }

        public void AddHistory(double fitness, FitType fitType)
        {
            IterationHistoryList.Add(new OptimizationIterationInfo<double>
            {
                Iteration = IterationHistoryList.Count,
                Fitness = fitness,
                FitDetectionResult = new FitDetectorResult<double> { FitType = fitType }
            });
        }

        public override OptimizationResult<double, Matrix<double>, Vector<double>> Optimize(
            OptimizationInputData<double, Matrix<double>, Vector<double>> inputData)
            => throw new NotSupportedException();

        public override OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> GetOptions() => Options;
    }

    [Fact]
    public void LossFunctionBase_EnsureTargetMatchesPredicted_ParityAndValidation()
    {
        var lossF = new TestClassificationLoss<float>();
        var predF = new Tensor<float>(new[] { 4, 8, 10 });
        var targetF = new Tensor<float>(new[] { 4, 8 });
        for (int i = 0; i < targetF.Length; i++)
        {
            targetF[i] = i % 10;
        }

        var oneHotF = lossF.InvokeEnsureTargetMatchesPredicted(predF, targetF);
        Assert.Equal(new[] { 4, 8, 10 }, oneHotF.Shape.ToArray());
        var ohSpan = oneHotF.AsSpan();
        for (int i = 0; i < targetF.Length; i++)
        {
            int expected = i % 10;
            for (int c = 0; c < 10; c++)
            {
                Assert.Equal(c == expected ? 1f : 0f, ohSpan[i * 10 + c]);
            }
        }

        // Same rank returns same reference
        Assert.Same(oneHotF, lossF.InvokeEnsureTargetMatchesPredicted(predF, oneHotF));

        // Invalid fractional index throws ArgumentException
        var badFrac = new Tensor<float>(new[] { 4, 8 });
        badFrac[5] = 2.5f;
        var exFrac = Assert.Throws<ArgumentException>(() => lossF.InvokeEnsureTargetMatchesPredicted(predF, badFrac));
        Assert.Contains("position 5", exFrac.Message);

        // NaN throws ArgumentException
        var badNan = new Tensor<float>(new[] { 4, 8 });
        badNan[3] = float.NaN;
        var exNan = Assert.Throws<ArgumentException>(() => lossF.InvokeEnsureTargetMatchesPredicted(predF, badNan));
        Assert.Contains("position 3", exNan.Message);

        // Out of range throws ArgumentOutOfRangeException
        var badRange = new Tensor<float>(new[] { 4, 8 });
        badRange[7] = 10f;
        var exRange = Assert.Throws<ArgumentOutOfRangeException>(() => lossF.InvokeEnsureTargetMatchesPredicted(predF, badRange));
        Assert.Contains("position 7", exRange.Message);

        // Negative throws ArgumentOutOfRangeException
        var badNeg = new Tensor<float>(new[] { 4, 8 });
        badNeg[2] = -1f;
        Assert.Throws<ArgumentOutOfRangeException>(() => lossF.InvokeValidateIndexTargetOutsidePlan(badNeg));

        // Double path parity
        var lossD = new TestClassificationLoss<double>();
        var predD = new Tensor<double>(new[] { 3, 5 });
        var targetD = new Tensor<double>(new[] { 3 });
        targetD[0] = 0.0;
        targetD[1] = 4.0;
        targetD[2] = 2.0;
        var oneHotD = lossD.InvokeEnsureTargetMatchesPredicted(predD, targetD);
        Assert.Equal(1.0, oneHotD.AsSpan()[0]);
        Assert.Equal(1.0, oneHotD.AsSpan()[5 + 4]);
        Assert.Equal(1.0, oneHotD.AsSpan()[10 + 2]);
    }

    [Fact]
    public void ActivationFunctionBase_VectorTensorAndBackward_Parity()
    {
        var act = new TestCubicActivation<float>();
        var vec = new Vector<float>(new float[] { -2f, -0.5f, 0f, 1.5f, 3f });

        var actVec = act.Activate(vec);
        for (int i = 0; i < vec.Length; i++)
        {
            Assert.Equal(vec[i] * vec[i] * vec[i], actVec[i], 5);
        }

        var jac = act.Derivative(vec);
        Assert.Equal(vec.Length, jac.Rows);
        Assert.Equal(vec.Length, jac.Columns);
        for (int i = 0; i < vec.Length; i++)
        {
            for (int j = 0; j < vec.Length; j++)
            {
                float expected = i == j ? 3f * vec[i] * vec[i] : 0f;
                Assert.Equal(expected, jac[i, j], 5);
            }
        }

        var tensor = new Tensor<float>(new[] { 2, 3 });
        var grad = new Tensor<float>(new[] { 2, 3 });
        for (int i = 0; i < 6; i++)
        {
            tensor[i] = (i - 2) * 0.5f;
            grad[i] = (i + 1) * 0.25f;
        }

        var actT = act.Activate(tensor);
        var derT = act.Derivative(tensor);
        var bwdT = act.Backward(tensor, grad);
        for (int i = 0; i < 6; i++)
        {
            float x = tensor.AsSpan()[i];
            float g = grad.AsSpan()[i];
            Assert.Equal(x * x * x, actT.AsSpan()[i], 5);
            Assert.Equal(3f * x * x, derT.AsSpan()[i], 5);
            Assert.Equal(3f * x * x * g, bwdT.AsSpan()[i], 5);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task DataLoaders_BatchIterationAndStreaming_Parity()
    {
        var loader = new TestInMemoryLoader(100, batchSize: 16);
        await loader.LoadAsync();
        Assert.Equal(7, loader.BatchCount);

        var expectedBatchSizes = new[] { 16, 16, 16, 16, 16, 16, 4 };
        var identity = Enumerable.Range(0, 100).ToArray();

        var unshuffledBatches = loader.GetBatches(batchSize: 16, shuffle: false).ToList();
        Assert.Equal(expectedBatchSizes, unshuffledBatches.Select(b => b.Features.Length).ToArray());
        var unshuffled = unshuffledBatches.SelectMany(b => b.Features).ToArray();
        Assert.Equal(identity, unshuffled);

        var shuf1Batches = loader.GetBatches(batchSize: 16, shuffle: true, seed: 42).ToList();
        Assert.Equal(expectedBatchSizes, shuf1Batches.Select(b => b.Features.Length).ToArray());
        var shuf1 = shuf1Batches.SelectMany(b => b.Features).ToArray();
        var shuf2 = loader.GetBatches(batchSize: 16, shuffle: true, seed: 42).SelectMany(b => b.Features).ToArray();
        Assert.Equal(shuf1, shuf2);
        Assert.Equal(identity, shuf1.OrderBy(x => x).ToArray());
        // shuffle: true must actually permute: seed 42 over 100 samples is not the identity order.
        Assert.NotEqual(identity, shuf1);

        var asyncShuf = new List<int>();
        var asyncBatchSizes = new List<int>();
        await foreach (var b in loader.GetBatchesAsync(batchSize: 16, shuffle: true, seed: 42))
        {
            asyncBatchSizes.Add(b.Features.Length);
            asyncShuf.AddRange(b.Features);
        }
        Assert.Equal(expectedBatchSizes, asyncBatchSizes.ToArray());
        Assert.Equal(shuf1, asyncShuf.ToArray());

        // StreamingDataLoaderBase parity between 1 worker and 4 workers
        var stream1 = new TestStreamingLoader(100, batchSize: 16, prefetchCount: 2, numWorkers: 1);
        var stream4 = new TestStreamingLoader(100, batchSize: 16, prefetchCount: 2, numWorkers: 4);
        await stream1.LoadAsync();
        await stream4.LoadAsync();

        var s1Batches = stream1.GetBatches(shuffle: true, seed: 123).ToList();
        Assert.Equal(expectedBatchSizes, s1Batches.Select(b => b.Inputs.Length).ToArray());
        foreach (var b in s1Batches)
        {
            Assert.Equal(b.Inputs.Length, b.Outputs.Length);
            for (int i = 0; i < b.Inputs.Length; i++)
            {
                Assert.Equal(b.Inputs[i] * 2, b.Outputs[i]);
            }
        }
        var s1Sync = s1Batches.SelectMany(b => b.Inputs).ToArray();
        // Every ID 0..99 delivered exactly once (an empty stream would fail here).
        Assert.Equal(identity, s1Sync.OrderBy(x => x).ToArray());

        var s4Async = new List<int>();
        var s4BatchSizes = new List<int>();
        await foreach (var b in stream4.GetBatchesAsync(shuffle: true, seed: 123))
        {
            Assert.Equal(b.Inputs.Length, b.Outputs.Length);
            for (int i = 0; i < b.Inputs.Length; i++)
            {
                Assert.Equal(b.Inputs[i] * 2, b.Outputs[i]);
            }
            s4BatchSizes.Add(b.Inputs.Length);
            s4Async.AddRange(b.Inputs);
        }
        Assert.Equal(expectedBatchSizes, s4BatchSizes.ToArray());
        Assert.Equal(identity, s4Async.OrderBy(x => x).ToArray());
        Assert.Equal(s1Sync, s4Async.ToArray());
    }

    [Fact]
    public void OptimizerBase_ShouldEarlyStop_Parity()
    {
        var opts = new OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>
        {
            UseEarlyStopping = true,
            EarlyStoppingPatience = 5,
            BadFitPatience = 3
        };
        var opt = new TestEarlyStopOptimizer(opts);

        // Fewer than patience -> false
        for (int i = 0; i < 4; i++)
        {
            opt.AddHistory(10.0 - i, FitType.GoodFit);
        }
        Assert.False(opt.ShouldEarlyStop());

        // Plateau: 5 iterations with no improvement over best -> true
        for (int i = 0; i < 5; i++)
        {
            opt.AddHistory(10.0, FitType.GoodFit);
        }
        Assert.True(opt.ShouldEarlyStop());
    }

    [Fact(Timeout = 120000)]
    public async Task Benchmark_Wave2BaseClassHotpaths()
    {
        static (double MedianMs, long AllocBytes) Measure(Action action, int warmup, int runs)
        {
            for (int i = 0; i < warmup; i++) action();
            var times = new double[runs];
            long allocTotal = 0;
            for (int r = 0; r < runs; r++)
            {
                long allocBefore = GetThreadAllocatedBytes();
                long t0 = Stopwatch.GetTimestamp();
                action();
                long t1 = Stopwatch.GetTimestamp();
                long allocAfter = GetThreadAllocatedBytes();
                times[r] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
                allocTotal += (allocAfter - allocBefore);
            }
            Array.Sort(times);
            return (times[runs / 2], allocTotal / runs);
        }

        // 1. LossFunctionBase.EnsureTargetMatchesPredicted + ValidateIndexTargetOutsidePlan
        var loss = new TestClassificationLoss<float>();
        var pred = new Tensor<float>(new[] { 32, 64, 128 });
        var target = new Tensor<float>(new[] { 32, 64 });
        for (int i = 0; i < target.Length; i++) target[i] = i % 128;

        var lossOneHot = Measure(() =>
        {
            for (int i = 0; i < 20; i++)
            {
                _ = loss.InvokeEnsureTargetMatchesPredicted(pred, target);
            }
        }, warmup: 2, runs: 5);

        var lossValidate = Measure(() =>
        {
            for (int i = 0; i < 200; i++)
            {
                loss.InvokeValidateIndexTargetOutsidePlan(target);
            }
        }, warmup: 2, runs: 5);

        // 2. ActivationFunctionBase (Vector Activate/Derivative, Tensor Activate/Derivative/Backward)
        var act = new TestCubicActivation<float>();
        var actTensor = new Tensor<float>(new[] { 64, 256 });
        var actGrad = new Tensor<float>(new[] { 64, 256 });
        var actVec = new Vector<float>(256);
        for (int i = 0; i < actTensor.Length; i++)
        {
            actTensor[i] = (i % 17) * 0.1f;
            actGrad[i] = 0.5f;
        }
        for (int i = 0; i < actVec.Length; i++) actVec[i] = i * 0.01f;

        var actOps = Measure(() =>
        {
            for (int i = 0; i < 50; i++)
            {
                _ = act.Activate(actVec);
                _ = act.Derivative(actVec);
                _ = act.Activate(actTensor);
                _ = act.Derivative(actTensor);
                _ = act.Backward(actTensor, actGrad);
            }
        }, warmup: 2, runs: 5);

        // 3. InputOutputDataLoaderBase (GetBatches unshuffled & shuffled)
        var ioLoader = new TestInMemoryLoader(65536, batchSize: 64);
        await ioLoader.LoadAsync();

        var ioUnshuf = Measure(() =>
        {
            for (int e = 0; e < 5; e++)
            {
                foreach (var _ in ioLoader.GetBatches(batchSize: 64, shuffle: false)) { }
            }
        }, warmup: 1, runs: 5);

        var ioShuf = Measure(() =>
        {
            for (int e = 0; e < 5; e++)
            {
                foreach (var _ in ioLoader.GetBatches(batchSize: 64, shuffle: true, seed: 42)) { }
            }
        }, warmup: 1, runs: 5);

        // 4. StreamingDataLoaderBase (GetBatchesAsync with 4 workers)
        var streamLoader = new TestStreamingLoader(4096, batchSize: 64, prefetchCount: 2, numWorkers: 4);
        await streamLoader.LoadAsync();

        double[] streamTimes = new double[5];
        long streamAllocTotal = 0;
        for (int w = 0; w < 1; w++)
        {
            await foreach (var _ in streamLoader.GetBatchesAsync(shuffle: true, seed: 42)) { }
        }
        for (int r = 0; r < 5; r++)
        {
            long a0 = GetProcessAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            await foreach (var _ in streamLoader.GetBatchesAsync(shuffle: true, seed: 42)) { }
            long t1 = Stopwatch.GetTimestamp();
            long a1 = GetProcessAllocatedBytes();
            streamTimes[r] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            streamAllocTotal += (a1 - a0);
        }
        Array.Sort(streamTimes);

        // 5. OptimizerBase.ShouldEarlyStop
        var opt = new TestEarlyStopOptimizer(new OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>
        {
            UseEarlyStopping = true,
            EarlyStoppingPatience = 20,
            BadFitPatience = 10
        });
        for (int i = 0; i < 500; i++)
        {
            opt.AddHistory(100.0 - i * 0.1, FitType.GoodFit);
        }
        var earlyStop = Measure(() =>
        {
            for (int i = 0; i < 5000; i++)
            {
                _ = opt.ShouldEarlyStop();
            }
        }, warmup: 2, runs: 5);

        // Untimed validation of every benchmarked workload against independent references.
        // 1. One-hot: each (b, t) row has exactly one 1 at target % 128; validation accepts the valid targets.
        var benchOneHot = loss.InvokeEnsureTargetMatchesPredicted(pred, target);
        Assert.Equal(new[] { 32, 64, 128 }, benchOneHot.Shape.ToArray());
        var benchOneHotSpan = benchOneHot.AsSpan();
        for (int i = 0; i < target.Length; i++)
        {
            int hot = i % 128;
            for (int c = 0; c < 128; c++)
            {
                Assert.Equal(c == hot ? 1f : 0f, benchOneHotSpan[i * 128 + c]);
            }
        }
        loss.InvokeValidateIndexTargetOutsidePlan(target);

        // 2. Activation: x^3, 3x^2 (diagonal Jacobian for vectors), 3x^2 * g.
        var benchActVec = act.Activate(actVec);
        var benchJac = act.Derivative(actVec);
        for (int i = 0; i < actVec.Length; i++)
        {
            float x = actVec[i];
            Assert.Equal(x * x * x, benchActVec[i], 4);
            Assert.Equal(3f * x * x, benchJac[i, i], 4);
        }
        Assert.Equal(0f, benchJac[1, 0]);
        Assert.Equal(0f, benchJac[0, actVec.Length - 1]);
        var benchActT = act.Activate(actTensor);
        var benchDerT = act.Derivative(actTensor);
        var benchBwdT = act.Backward(actTensor, actGrad);
        for (int i = 0; i < actTensor.Length; i++)
        {
            float x = actTensor.AsSpan()[i];
            float g = actGrad.AsSpan()[i];
            Assert.Equal(x * x * x, benchActT.AsSpan()[i], 4);
            Assert.Equal(3f * x * x, benchDerT.AsSpan()[i], 4);
            Assert.Equal(3f * x * x * g, benchBwdT.AsSpan()[i], 4);
        }

        // 3. In-memory loader: 1024 batches of 64, every sample exactly once, unshuffled in order, shuffled permuted.
        var ioIdentity = Enumerable.Range(0, 65536).ToArray();
        var ioUnshufBatches = ioLoader.GetBatches(batchSize: 64, shuffle: false).ToList();
        Assert.Equal(1024, ioUnshufBatches.Count);
        Assert.All(ioUnshufBatches, b => Assert.Equal(64, b.Features.Length));
        Assert.Equal(ioIdentity, ioUnshufBatches.SelectMany(b => b.Features).ToArray());
        var ioShufBatches = ioLoader.GetBatches(batchSize: 64, shuffle: true, seed: 42).ToList();
        Assert.Equal(1024, ioShufBatches.Count);
        Assert.All(ioShufBatches, b => Assert.Equal(64, b.Features.Length));
        var ioShufFlat = ioShufBatches.SelectMany(b => b.Features).ToArray();
        Assert.NotEqual(ioIdentity, ioShufFlat);
        Assert.Equal(ioIdentity, ioShufFlat.OrderBy(x => x).ToArray());

        // 4. Streaming loader: 64 batches of 64, every ID 0..4095 exactly once, outputs = 2 * inputs.
        var streamIds = new List<int>();
        int streamBatchCount = 0;
        await foreach (var b in streamLoader.GetBatchesAsync(shuffle: true, seed: 42))
        {
            streamBatchCount++;
            Assert.Equal(64, b.Inputs.Length);
            Assert.Equal(64, b.Outputs.Length);
            for (int i = 0; i < b.Inputs.Length; i++)
            {
                Assert.Equal(b.Inputs[i] * 2, b.Outputs[i]);
            }
            streamIds.AddRange(b.Inputs);
        }
        Assert.Equal(64, streamBatchCount);
        Assert.Equal(Enumerable.Range(0, 4096).ToArray(), streamIds.OrderBy(x => x).ToArray());

        // 5. Early stop decision at the benchmark's patience (20): a window shorter than the patience never stops,
        // and a 20-iteration plateau after the best fitness stops.
        var shortOpt = new TestEarlyStopOptimizer(new OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>
        {
            UseEarlyStopping = true,
            EarlyStoppingPatience = 20,
            BadFitPatience = 10
        });
        for (int i = 0; i < 19; i++)
        {
            shortOpt.AddHistory(100.0 - i * 0.1, FitType.GoodFit);
        }
        Assert.False(shortOpt.ShouldEarlyStop());
        for (int i = 0; i < 20; i++)
        {
            shortOpt.AddHistory(100.0, FitType.GoodFit);
        }
        Assert.True(shortOpt.ShouldEarlyStop());

        _output.WriteLine($"BENCH_RESULT|LossOneHot(20x)|{lossOneHot.MedianMs:F3} ms|{lossOneHot.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|LossValidate(200x)|{lossValidate.MedianMs:F3} ms|{lossValidate.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ActivationBase(50x)|{actOps.MedianMs:F3} ms|{actOps.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|IODataLoaderUnshuf(5ep)|{ioUnshuf.MedianMs:F3} ms|{ioUnshuf.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|IODataLoaderShuf(5ep)|{ioShuf.MedianMs:F3} ms|{ioShuf.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|StreamingAsync4W(4096)|{streamTimes[2]:F3} ms|{streamAllocTotal / 5:N0} B");
        _output.WriteLine($"BENCH_RESULT|EarlyStop(5000x)|{earlyStop.MedianMs:F3} ms|{earlyStop.AllocBytes:N0} B");
    }
}
