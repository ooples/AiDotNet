using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.MixedPrecision;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// Acceptance and integration tests for distributed streaming training enablers (Issue #2554):
/// bucketed gradient reduction overlap, uneven micro-batch token-weighted synchronization,
/// empty tail-batch rank handling, all four data/state-parallel strategies (<c>DDP</c>, <c>ZeRO1</c>,
/// <c>ZeRO2</c>, <c>FSDP</c>), every tape step path (eager, accumulated, compiled/fused, streaming
/// 8-bit optimizer, and <see cref="TapeTrainingStepper{T}"/>), mixed precision with coordinated
/// overflow skipping, wall-clock auto-checkpointing, and cross-world-size checkpoint resume.
/// </summary>
[Collection("SequentialDistributedStreamingEnablers")]
public sealed partial class StreamingDistributedEnablersTests : IDisposable
{
    private const int InDim = 8;
    private const int HiddenDim = 16;
    private const int OutDim = 4;

    private readonly string _tempRoot = Path.Combine(
        Path.GetTempPath(),
        "aidotnet-dist-enablers-" + Guid.NewGuid().ToString("N"));

    public StreamingDistributedEnablersTests()
    {
        Directory.CreateDirectory(_tempRoot);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRoot))
            {
                Directory.Delete(_tempRoot, recursive: true);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    #region Deterministic Fixtures & Helpers

    internal static (Tensor<float>[] Inputs, Tensor<float>[] Targets) CreateRegressionDataset(int sampleCount, int seed = 101)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var inputs = new Tensor<float>[sampleCount];
        var targets = new Tensor<float>[sampleCount];

        for (int i = 0; i < sampleCount; i++)
        {
            var xArr = new float[InDim];
            for (int d = 0; d < InDim; d++)
            {
                xArr[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }

            var yArr = new float[OutDim];
            for (int o = 0; o < OutDim; o++)
            {
                float acc = 0.1f * (o + 1);
                for (int d = 0; d < InDim; d++)
                {
                    float w = ((d + o) % 2 == 0) ? 0.65f : -0.45f;
                    acc += w * xArr[d];
                }

                yArr[o] = acc;
            }

            inputs[i] = new Tensor<float>(new[] { InDim }, new Vector<float>(xArr));
            targets[i] = new Tensor<float>(new[] { OutDim }, new Vector<float>(yArr));
        }

        return (inputs, targets);
    }

    internal static StreamingDataLoader<float, Tensor<float>, Tensor<float>> CreateStreamingLoader(
        Tensor<float>[] inputs,
        Tensor<float>[] targets,
        int batchSize,
        int sampleDelayMs = 0)
    {
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: inputs.Length,
            sampleReader: async (idx, ct) =>
            {
                if (sampleDelayMs > 0)
                {
                    await Task.Delay(sampleDelayMs, ct).ConfigureAwait(false);
                }

                return (inputs[idx], targets[idx]);
            },
            batchSize: batchSize,
            prefetchCount: 1,
            numWorkers: 1);
    }

    internal static AdamOptimizer<float, Tensor<float>, Tensor<float>> CreateAdamOptimizer(
        double lr = 0.01,
        int epochs = 50,
        bool enableClipping = true,
        double maxGradNorm = 1.0,
        ILearningRateScheduler? scheduler = null)
    {
        var opts = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = lr,
            MaxIterations = epochs,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = enableClipping,
            MaxGradientNorm = maxGradNorm,
            LearningRateScheduler = scheduler,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
        };
        return new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, opts);
    }

    internal static FeedForwardNeuralNetwork<float> CreateMlp(
        IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>? optimizer = null)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(outputSize: HiddenDim, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: HiddenDim, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: OutDim, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim,
            outputSize: OutDim,
            layers: layers);
        var net = new FeedForwardNeuralNetwork<float>(
            arch,
            optimizer: optimizer,
            lossFunction: new MeanSquaredErrorLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, InDim }));
        return net;
    }

    internal static Vector<float> CreateInitialWeights(int seed = 77)
    {
        var probe = CreateMlp(CreateAdamOptimizer());
        int len = probe.GetParameters().Length;
        var rng = RandomHelper.CreateSeededRandom(seed);
        var arr = new float[len];
        for (int i = 0; i < len; i++)
        {
            arr[i] = (float)(rng.NextDouble() * 0.8 - 0.4);
        }

        return new Vector<float>(arr);
    }

    private static Transformer<float> CreateLazyCanaryTransformer(int seed)
    {
        var arch = new TransformerArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.SequenceClassification,
            numEncoderLayers: 1,
            numDecoderLayers: 0,
            numHeads: 2,
            modelDimension: 16,
            feedForwardDimension: 32,
            inputSize: 4,
            outputSize: 8,
            maxSequenceLength: 4,
            vocabularySize: 8,
            warmupSteps: 5,
            randomSeed: seed);
        return new Transformer<float>(arch, lossFunction: new CategoricalCrossEntropyLoss<float>());
    }

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) CreateSequenceClassificationDataset(int sampleCount, int seed = 303)
    {
        const int seqLen = 4;
        const int vocab = 8;
        var rng = RandomHelper.CreateSeededRandom(seed);
        var inputs = new Tensor<float>[sampleCount];
        var targets = new Tensor<float>[sampleCount];

        for (int i = 0; i < sampleCount; i++)
        {
            int cls = i % vocab;
            var tok = new float[seqLen];
            for (int t = 0; t < seqLen; t++)
            {
                tok[t] = (float)((cls + t + rng.Next(0, 2)) % vocab);
            }

            var oneHot = new float[vocab];
            oneHot[cls] = 1.0f;

            inputs[i] = new Tensor<float>(new[] { seqLen }, new Vector<float>(tok));
            targets[i] = new Tensor<float>(new[] { vocab }, new Vector<float>(oneHot));
        }

        return (inputs, targets);
    }

    private static Tensor<float> StackRows(Tensor<float>[] rows, int start, int count)
    {
        int width = rows[0].Length;
        var flat = new float[count * width];
        for (int i = 0; i < count; i++)
        {
            rows[start + i].Data.Span.CopyTo(flat.AsSpan(i * width, width));
        }

        return new Tensor<float>(new[] { count, width }, new Vector<float>(flat));
    }

    internal static double MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.False(float.IsNaN(a[i]) || float.IsInfinity(a[i]), $"Non-finite value at index {i} of first vector: {a[i]}");
            Assert.False(float.IsNaN(b[i]) || float.IsInfinity(b[i]), $"Non-finite value at index {i} of second vector: {b[i]}");
            double diff = Math.Abs((double)a[i] - b[i]);
            if (diff > max)
            {
                max = diff;
            }
        }

        return max;
    }

    private static double ComputeMse(FeedForwardNeuralNetwork<float> model, Tensor<float>[] inputs, Tensor<float>[] targets)
    {
        var x = StackRows(inputs, 0, inputs.Length);
        var y = StackRows(targets, 0, targets.Length);
        var pred = model.Predict(x);
        Assert.Equal(y.Length, pred.Length);
        double sumSq = 0.0;
        var pSpan = pred.AsSpan();
        var ySpan = y.AsSpan();
        for (int i = 0; i < pSpan.Length; i++)
        {
            double d = (double)pSpan[i] - ySpan[i];
            sumSq += d * d;
        }

        return sumSq / pSpan.Length;
    }

    internal static ICommunicationBackend<float>[] CreateBackends(int worldSize, bool useSharedMemory)
    {
        string sessionId = "dist_" + Guid.NewGuid().ToString("N");
        var backends = new ICommunicationBackend<float>[worldSize];
        for (int r = 0; r < worldSize; r++)
        {
            backends[r] = useSharedMemory
                ? new SharedMemoryCommunicationBackend<float>(r, worldSize, sessionId, slotCapacityBytes: 2L * 1024L * 1024L, timeoutMilliseconds: 30_000)
                : new InMemoryCommunicationBackend<float>(r, worldSize, sessionId);
        }

        return backends;
    }

    internal static void ShutdownBackends(IEnumerable<ICommunicationBackend<float>> backends)
    {
        foreach (var backend in backends)
        {
            try
            {
                if (backend.IsInitialized)
                {
                    backend.Shutdown();
                }

                if (backend is IDisposable disp)
                {
                    disp.Dispose();
                }
            }
            catch (Exception)
            {
            }
        }
    }

    private static IReadOnlyList<Tensor<float>> GetTrainableParameters(NeuralNetworkBase<float> model) =>
        model.Layers.OfType<ITrainableLayer<float>>().SelectMany(l => l.GetTrainableParameters()).ToList();

    private static GpuAccelerationConfig CpuOnlyConfig() => new GpuAccelerationConfig
    {
        DeviceType = GpuDeviceType.CPU,
        UsageLevel = GpuUsageLevel.AlwaysCpu,
    };

    #endregion

    #region (a) Exact Gradient & Trajectory Parity

    [Fact(Timeout = 60000)]
    public async Task ExactGradientParity_MultiBucketAsyncOverlap_MatchesSingleRankGradients()
    {
        var init = CreateInitialWeights(seed: 51);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 8, seed: 901);
        var lossFn = new MeanSquaredErrorLoss<float>();

        // Single-rank B=8 reference gradients
        var singleModel = CreateMlp(CreateAdamOptimizer());
        singleModel.SetParameters(init.Clone());
        var singleParams = GetTrainableParameters(singleModel);
        var fullX = StackRows(inputs, 0, 8);
        var fullY = StackRows(targets, 0, 8);
        Dictionary<Tensor<float>, Tensor<float>> singleGrads;
        using (var tape = new GradientTape<float>())
        {
            var pred = singleModel.ForwardForTraining(fullX);
            var loss = lossFn.ComputeTapeLoss(pred, fullY);
            singleGrads = tape.ComputeGradients(loss, sources: singleParams);
        }

        // Two-rank B0=4, B1=4 with tiny 64-byte buckets to force multi-bucket async overlap
        var backends = CreateBackends(worldSize: 2, useSharedMemory: true);
        try
        {
            var rankParams = new IReadOnlyList<Tensor<float>>[2];
            var rankGrads = new Dictionary<Tensor<float>, Tensor<float>>[2];
            var rankBucketCounts = new int[2];

            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                backends[rank].Initialize();
                var model = CreateMlp(CreateAdamOptimizer());
                model.SetParameters(init.Clone());
                var prms = GetTrainableParameters(model);
                rankParams[rank] = prms;

                using var reducer = new GradientBucketReducer<float>(
                    backends[rank],
                    prms,
                    bucketSizeBytes: 64,
                    overlapCommunication: true,
                    useReduceScatter: false);
                rankBucketCounts[rank] = reducer.BucketCount;

                var localX = StackRows(inputs, rank * 4, 4);
                var localY = StackRows(targets, rank * 4, 4);
                var grads = new Dictionary<Tensor<float>, Tensor<float>>();

                reducer.BeginStep(rankWeight: 0.5);
                using (var tape = new GradientTape<float>())
                {
                    var pred = model.ForwardForTraining(localX);
                    var loss = lossFn.ComputeTapeLoss(pred, localY);
                    tape.ComputeGradientsStreaming(loss, prms, (p, g) =>
                    {
                        grads[p] = g;
                        reducer.NotifyGradientReady(p, g);
                    });
                }

                reducer.FlushAndSynchronize(grads, out _);
                rankGrads[rank] = grads;
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.True(rankBucketCounts[0] >= 3, $"Expected >=3 buckets with 64B cap, got {rankBucketCounts[0]}.");
            Assert.Equal(rankBucketCounts[0], rankBucketCounts[1]);

            for (int pIdx = 0; pIdx < singleParams.Count; pIdx++)
            {
                var refG = singleGrads[singleParams[pIdx]].ToVector();
                var r0Param = rankParams[0][pIdx];
                var r1Param = rankParams[1][pIdx];

                Assert.True(MaxAbsDiff(refG, rankGrads[0][r0Param].ToVector()) < 1e-5,
                    $"Rank 0 reduced gradient mismatch on param {pIdx}.");
                Assert.True(MaxAbsDiff(rankGrads[0][r0Param].ToVector(), rankGrads[1][r1Param].ToVector()) < 1e-6,
                    $"Rank 0 vs Rank 1 reduced gradient mismatch on param {pIdx}.");
            }
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    [Theory(Timeout = 90000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ExactTrajectoryParity_TwoRanksStreaming_MatchesSingleRank(bool useSharedMemory)
    {
        const int sampleCount = 24;
        const int dataSeed = 2026;
        const long maxSteps = 6;
        var init = CreateInitialWeights(seed: 88);
        var (inputs, targets) = CreateRegressionDataset(sampleCount, seed: 404);

        // 1-Rank B=8 reference
        var singleOpt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 0.5);
        var singleModel = CreateMlp(singleOpt);
        singleModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(singleModel)
            .ConfigureOptimizer(singleOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = maxSteps,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var expectedWeights = singleModel.GetParameters();
        Assert.True(MaxAbsDiff(init, expectedWeights) > 1e-3, "Training must move weights meaningfully.");

        // 2-Rank B0=4, B1=4
        var backends = CreateBackends(worldSize: 2, useSharedMemory: useSharedMemory);
        try
        {
            var rankModels = new FeedForwardNeuralNetwork<float>[2];
            var rankResults = new AiModelResult<float, Tensor<float>, Tensor<float>>[2];

            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 0.5);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                rankModels[rank] = model;

                var shardingCfg = new ShardingConfiguration<float>(backends[rank])
                {
                    OverlapCommunication = true,
                    GradientBucketSizeBytes = 128,
                };

                rankResults[rank] = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = maxSteps,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP, shardingCfg)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.IsAssignableFrom<IShardedModel<float, Tensor<float>, Tensor<float>>>(rankResults[0].Model);
            Assert.IsAssignableFrom<IShardedModel<float, Tensor<float>, Tensor<float>>>(rankResults[1].Model);

            var r0Weights = rankModels[0].GetParameters();
            var r1Weights = rankModels[1].GetParameters();
            Assert.True(MaxAbsDiff(r0Weights, r1Weights) < 1e-6,
                $"Rank 0 and Rank 1 weights diverged: {MaxAbsDiff(r0Weights, r1Weights)}");
            Assert.True(MaxAbsDiff(expectedWeights, r0Weights) < 1e-5,
                $"2-rank trajectory diverged from 1-rank reference: {MaxAbsDiff(expectedWeights, r0Weights)}");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    // Two in-process ranks (threads of one process) run the compiled data-parallel update to the end and stay in step.
    // The first compiled step used to hold a process-wide allocation gate across the update's collectives: the rank
    // holding it waited in the vote for its peer, which waited for the gate, until the collective timed out.
    [Fact(Timeout = 180000)]
    public async Task CompiledDataParallelUpdate_TwoInProcessRanks_TrainWithoutDeadlock_AndAgree()
    {
        var init = CreateInitialWeights(seed: 123);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 16, seed: 555);   // global batch 8: two full steps
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.01, enableClipping: false, maxGradNorm: 1.0);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 777,
                        MaxSteps = 6,
                        DataParallelUpdateInCompiledPlan = true,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
                var trained = model.GetParameters().ToArray();
                // Dropping the lifecycle on a thread whose last step engaged the in-plan update must not throw, then or
                // after: Invalidate used to dispose the plan before detaching its gradient exchange, so the detach threw
                // ObjectDisposedException and left the engagement behind, failing every later Invalidate on the thread
                // (every model-family test's setup calls it). Keyed by the model: after the await this need not be the
                // thread that ran the last step, and the parameterless overload acts on the calling thread's state only.
                Assert.NotEmpty(AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlansOf(model));
                AiDotNet.Training.CompiledTapeTrainingStep<float>.Invalidate(model);
                Assert.Empty(AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlansOf(model));
                AiDotNet.Training.CompiledTapeTrainingStep<float>.Invalidate(model);
                return trained;
            })).ToArray();
            long inPlanStepsBefore = AiDotNet.Training.CompiledTapeTrainingStep<float>.DistributedCompiledUpdateDiagnostics.Steps;
            var all = Task.WhenAll(tasks);
            Assert.Same(all, await Task.WhenAny(all, Task.Delay(TimeSpan.FromSeconds(150))));
            var results = await all;
            // The update ran in the plan (eager DDP would also leave the ranks equal).
            Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<float>.DistributedCompiledUpdateDiagnostics.Steps > inPlanStepsBefore,
                "the in-plan data-parallel update never engaged");
            Assert.Equal(results[0], results[1]);
            Assert.NotEqual(init.ToArray(), results[0]);
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    // The compiled data-parallel update needs every rank to have a batch. A tail step that leaves one rank empty must
    // fail on every rank, agreed before any rank enters the plan's exchange: a rank that threw alone would leave its peer
    // waiting in the gradient all-reduce until the collective timeout.
    [Fact(Timeout = 120000)]
    public async Task CompiledDataParallelUpdate_TailStepWithAnEmptyRank_FailsOnEveryRankWithoutHanging()
    {
        var init = CreateInitialWeights(seed: 123);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 9, seed: 555);   // global batch 8: the tail is 1 sample
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.01, enableClipping: false, maxGradNorm: 1.0);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                try
                {
                    await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                        .ConfigureModel(model)
                        .ConfigureOptimizer(opt)
                        .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                        {
                            Seed = 777,
                            MaxSteps = 4,
                            DataParallelUpdateInCompiledPlan = true,
                        })
                        .ConfigureGpuAcceleration(CpuOnlyConfig())
                        .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                        .BuildAsync();
                    return "completed";
                }
                catch (NotSupportedException ex) when (ex.Message.Contains("received no samples"))
                {
                    return "refused";
                }
            })).ToArray();
            var all = Task.WhenAll(tasks);
            Assert.Same(all, await Task.WhenAny(all, Task.Delay(TimeSpan.FromSeconds(90))));
            Assert.All(await all, outcome => Assert.Equal("refused", outcome));
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (b) Uneven Micro-Batches + Token-Weighted Reduction + Tail Batches

    [Theory(Timeout = 90000)]
    [InlineData(20, 3)] // Global=8 (6+2): steps 0,1 = 6+2; step 2 tail = 4 samples split 3+1
    [InlineData(17, 6)] // Global=8 (6+2): 2 epochs; step 2 & step 5 tail = 1 sample split 1+0 (Rank 1 empty!)
    public async Task UnevenMicroBatches_TokenWeightedAndEmptyTailRank_MatchesSingleRankWithoutHanging(
        int sampleCount,
        long maxSteps)
    {
        const int dataSeed = 777;
        var init = CreateInitialWeights(seed: 123);
        var (inputs, targets) = CreateRegressionDataset(sampleCount, seed: 555);

        // 1-Rank B=8 reference (dropLast defaults to false, so tail batch has 4 or 1 samples)
        var singleOpt = CreateAdamOptimizer(lr: 0.01, enableClipping: true, maxGradNorm: 0.4);
        var singleModel = CreateMlp(singleOpt);
        singleModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(singleModel)
            .ConfigureOptimizer(singleOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = maxSteps,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var expected = singleModel.GetParameters();

        // 2-Rank uneven B0=6, B1=2 (GlobalBatch=8)
        int[] rankBatchSizes = { 6, 2 };
        var backends = CreateBackends(worldSize: 2, useSharedMemory: true);
        try
        {
            var rankModels = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.01, enableClipping: true, maxGradNorm: 0.4);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                rankModels[rank] = model;

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: rankBatchSizes[rank]), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = maxSteps,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            var r0 = rankModels[0].GetParameters();
            var r1 = rankModels[1].GetParameters();
            Assert.True(MaxAbsDiff(r0, r1) < 1e-6,
                $"Uneven SampleCount={sampleCount}: Rank 0 and Rank 1 diverged by {MaxAbsDiff(r0, r1)}.");
            Assert.True(MaxAbsDiff(expected, r0) < 1e-5,
                $"Uneven SampleCount={sampleCount}: 2-rank (6+2) diverged from 1-rank (8) by {MaxAbsDiff(expected, r0)}.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    /// <summary>
    /// With batchSize 4, a rank holding eight rows takes TrainWithGradientAccumulation's accumulated path while a peer
    /// holding two falls back to Train. Both paths issue the same step collectives in the same order (training-set
    /// count, logical-batch count, initial parameter broadcast); the accumulated path used to broadcast first, so on
    /// the first step it waited in the broadcast while its peer summed a count.
    /// </summary>
    [Fact(Timeout = 90000)]
    public async Task GradientAccumulation_OneRankAccumulatesWhileAPeerFallsBackToTrain_SynchronizesOneStep()
    {
        var (inputs, targets) = CreateRegressionDataset(10, seed: 4242);
        var rankInits = new[] { CreateInitialWeights(seed: 11), CreateInitialWeights(seed: 12) };

        // Shared memory: its collectives run in one sequence across kinds, as Gloo's do. The in-memory backend keys
        // each kind (all-reduce, broadcast) by its own counter, so it would pair the two ranks' calls in any order.
        var backends = CreateBackends(worldSize: 2, useSharedMemory: true);
        try
        {
            var rankParams = new Vector<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                using var coord = new DistributedTapeCoordinator<float>(backends[rank], DistributedStrategy.DDP);
                var opt = CreateAdamOptimizer(lr: 0.05, enableClipping: false);
                var model = CreateMlp(opt);
                // Different starting weights per rank: only the broadcast makes them agree.
                model.SetParameters(rankInits[rank].Clone());
                model.SetBaseTrainOptimizer(opt);
                model.FusedSession.IsDisabled = true;
                model.DistributedCoordinator = coord;
                try
                {
                    if (rank == 0)
                        model.TrainWithGradientAccumulation(StackRows(inputs, 0, 8), StackRows(targets, 0, 8), batchSize: 4);
                    else
                        model.TrainWithGradientAccumulation(StackRows(inputs, 8, 2), StackRows(targets, 8, 2), batchSize: 4);
                    rankParams[rank] = model.GetParameters();
                }
                finally
                {
                    model.DistributedCoordinator = null;
                }
            })).ToArray();

            var all = Task.WhenAll(tasks);
            var finished = await Task.WhenAny(all, Task.Delay(TimeSpan.FromSeconds(60)));
            Assert.True(ReferenceEquals(finished, all),
                "An accumulating rank and a Train-fallback rank did not complete one synchronized step within 60 s.");
            await all;

            Assert.True(MaxAbsDiff(rankParams[0], rankParams[1]) < 1e-6,
                $"The ranks diverged by {MaxAbsDiff(rankParams[0], rankParams[1])} after one step.");
            Assert.True(MaxAbsDiff(rankInits[0], rankParams[0]) > 1e-6, "The step must move rank 0's weights.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (c) All 4 Strategies on Streaming + Lazy Layer Initialization

    [Theory(Timeout = 120000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO1)]
    [InlineData(DistributedStrategy.ZeRO2)]
    [InlineData(DistributedStrategy.FSDP)]
    public async Task AllFourStrategies_LazyLayerInit_SynchronizeInitialParamsAndReturnShardedModel(
        DistributedStrategy strategy)
    {
        var (trainX, trainY) = CreateSequenceClassificationDataset(sampleCount: 16, seed: 801);
        var (valX, valY) = CreateSequenceClassificationDataset(sampleCount: 8, seed: 802);

        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var initialCounts = new int[2];
            var results = new AiModelResult<float, Tensor<float>, Tensor<float>>[2];
            var models = new Transformer<float>[2];

            // Give Rank 0 and Rank 1 DIFFERENT constructor seeds (11 vs 99) so Rank-0 initial broadcast
            // AFTER lazy parameter materialization is strictly required for weight agreement!
            int[] modelSeeds = { 11, 99 };

            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var model = CreateLazyCanaryTransformer(seed: modelSeeds[rank]);
                initialCounts[rank] = model.GetParameters().Length;
                models[rank] = model;

                var opt = CreateAdamOptimizer(lr: 0.005, epochs: 10, enableClipping: true, maxGradNorm: 1.0);
                results[rank] = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(trainX, trainY, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 42,
                        MaxSteps = 6,
                        ValidationLoader = CreateStreamingLoader(valX, valY, batchSize: 4),
                        ValidateEveryNSteps = 3,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], strategy)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            for (int r = 0; r < 2; r++)
            {
                var sharded = Assert.IsAssignableFrom<IShardedModel<float, Tensor<float>, Tensor<float>>>(results[r].Model);
                Assert.True(sharded.ParameterCount > initialCounts[r],
                    $"Strategy {strategy}: expected lazy layer parameters to materialize ({sharded.ParameterCount} <= {initialCounts[r]}).");
            }

            var w0 = models[0].GetParameters();
            var w1 = models[1].GetParameters();
            Assert.True(MaxAbsDiff(w0, w1) < 1e-5,
                $"Strategy {strategy}: Rank 0 and Rank 1 weights were not synchronized ({MaxAbsDiff(w0, w1)}).");

            var evalBatch = StackRows(valX, 0, 4);
            var pred = results[0].Predict(evalBatch);
            Assert.All(pred.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    [Theory(Timeout = 90000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO1)]
    [InlineData(DistributedStrategy.ZeRO2)]
    [InlineData(DistributedStrategy.FSDP)]
    public async Task AllFourStrategies_ConvergeAndMatchSingleRankTrajectory(DistributedStrategy strategy)
    {
        var init = CreateInitialWeights(seed: 64);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 32, seed: 606);
        double initialMse = ComputeMse(
            new Func<FeedForwardNeuralNetwork<float>>(() =>
            {
                var m = CreateMlp(CreateAdamOptimizer());
                m.SetParameters(init.Clone());
                return m;
            })(),
            inputs,
            targets);

        // Single-rank B=8 reference over 10 steps
        var refOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.3);
        var refModel = CreateMlp(refOpt);
        refModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(refOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 999,
                MaxSteps = 10,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var refWeights = refModel.GetParameters();

        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var models = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.3);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                models[rank] = model;

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 999,
                        MaxSteps = 10,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], strategy)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            double finalMse = ComputeMse(models[0], inputs, targets);
            Assert.True(finalMse < initialMse,
                $"Strategy {strategy} did not reduce MSE: initial={initialMse:F4}, final={finalMse:F4}.");
            Assert.True(MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters()) < 1e-6);
            Assert.True(MaxAbsDiff(refWeights, models[0].GetParameters()) < 1e-4,
                $"Strategy {strategy} trajectory drifted from 1-rank reference by {MaxAbsDiff(refWeights, models[0].GetParameters())}.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (d) Every Tape Step Path + Global-Norm Clipping Ahead of Optimizer

    [Theory(Timeout = 90000)]
    [InlineData("Eager")]
    [InlineData("CompiledFused")]
    [InlineData("GradientAccumulation")]
    public async Task TapePaths_SynchronizeBeforeGlobalNormClipping_MatchesSingleRankClippedStep(string pathMode)
    {
        // Tight MaxGradientNorm = 0.05 guarantees global-norm clipping fires on every step.
        // If clipping ran per-rank BEFORE AllReduce, 0.5*clip(g0) + 0.5*clip(g1) != clip(0.5*(g0+g1))!
        const double tightClipNorm = 0.05;
        const int dataSeed = 31415;
        var init = CreateInitialWeights(seed: 314);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 24, seed: 2718);

        var refOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: tightClipNorm);
        var refModel = CreateMlp(refOpt);
        refModel.SetParameters(init.Clone());
        refModel.SetBaseTrainOptimizer(refOpt);
        if (pathMode == "Eager" || pathMode == "GradientAccumulation")
        {
            refModel.FusedSession.IsDisabled = true;
        }

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(refOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 5,
                GradientAccumulationSteps = 1,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var refWeights = refModel.GetParameters();

        int perRankMicroBatch = pathMode == "GradientAccumulation" ? 2 : 4;
        int accumSteps = pathMode == "GradientAccumulation" ? 2 : 1; // 2 ranks * 2 microbatches * 2 samples = 8 global!

        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var models = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: tightClipNorm);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                model.SetBaseTrainOptimizer(opt);
                if (pathMode == "Eager")
                {
                    model.FusedSession.IsDisabled = true;
                }

                models[rank] = model;

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: perRankMicroBatch), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = 5,
                        GradientAccumulationSteps = accumSteps,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.True(MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters()) < 1e-6);
            Assert.True(MaxAbsDiff(refWeights, models[0].GetParameters()) < 1e-5,
                $"Tape path '{pathMode}' diverged from 1-rank clipped trajectory by {MaxAbsDiff(refWeights, models[0].GetParameters())}.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    [Fact(Timeout = 90000)]
    public async Task TapePath_Streaming8BitOptimizer_SynchronizesAcrossRanksAndMatchesSingleRank()
    {
        var init = CreateInitialWeights(seed: 420);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 24, seed: 421);

        var refOpt = CreateAdamOptimizer(lr: 0.01, enableClipping: false);
        var refModel = CreateMlp(refOpt);
        refModel.SetParameters(init.Clone());
        refModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        refModel.StreamingTrainingLearningRate = 0.01;
        double initialMse = ComputeMse(refModel, inputs, targets);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(refOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 505,
                MaxSteps = 8,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var refWeights = refModel.GetParameters();

        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var models = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.01, enableClipping: false);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                model.StreamingTraining = StreamingTrainingMode.ForceOn;
                model.StreamingTrainingLearningRate = 0.01;
                models[rank] = model;

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 505,
                        MaxSteps = 8,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            double finalMse = ComputeMse(models[0], inputs, targets);
            Assert.True(finalMse < initialMse, $"Streaming 8-bit distributed path did not reduce MSE ({initialMse} -> {finalMse}).");
            Assert.True(MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters()) < 1e-6,
                "Rank 0 and Rank 1 diverged under StreamingTrainingMode.ForceOn.");
            Assert.True(MaxAbsDiff(refWeights, models[0].GetParameters()) < 1e-4,
                $"2-rank StreamingTrainingMode.ForceOn diverged from 1-rank by {MaxAbsDiff(refWeights, models[0].GetParameters())}.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TapePath_TapeTrainingStepperDirect_SynchronizesAndClipsAcrossRanks()
    {
        var init = CreateInitialWeights(seed: 19);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 8, seed: 29);
        var lossFn = new MeanSquaredErrorLoss<float>();

        // 1-Rank direct TapeTrainingStepper.EagerStep reference (2 steps from fresh optimizer)
        var refEagerOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.05);
        var refEagerModel = CreateMlp(refEagerOpt);
        refEagerModel.SetParameters(init.Clone());
        var refEagerLayers = refEagerModel.Layers.OfType<ITrainableLayer<float>>().ToList();
        for (int s = 0; s < 2; s++)
        {
            TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
            {
                Layers = refEagerLayers,
                Input = StackRows(inputs, 0, 8),
                Target = StackRows(targets, 0, 8),
                Forward = x => refEagerModel.ForwardForTraining(x),
                ComputeLoss = (pred, y) => lossFn.ComputeTapeLoss(pred, y),
                Optimizer = refEagerOpt,
                ModelGradientClip = 0.05,
            }, refEagerModel);
        }

        var expectedAfterEager = refEagerModel.GetParameters().Clone();

        // 1-Rank direct TapeTrainingStepper.Step reference (2 compiled steps from fresh optimizer)
        var refCompOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.05);
        var refCompModel = CreateMlp(refCompOpt);
        refCompModel.SetParameters(init.Clone());
        var refStepper = TapeTrainingStepper<float>.ForOwner(refCompModel);
        var refCompLayers = refCompModel.Layers.OfType<ITrainableLayer<float>>().ToList();
        for (int s = 0; s < 2; s++)
        {
            refStepper.Step(new FusedTrainingStepRequest<float>
            {
                Layers = refCompLayers,
                Input = StackRows(inputs, 0, 8),
                Target = StackRows(targets, 0, 8),
                Forward = x => refCompModel.ForwardForTraining(x),
                ComputeLoss = (pred, y) => lossFn.ComputeTapeLoss(pred, y),
                Optimizer = refCompOpt,
                ModelGradientClip = 0.05,
            });
        }

        var expectedAfterCompiled = refCompModel.GetParameters();

        // 2-Rank direct TapeTrainingStepper with DistributedCoordinator attached (both EagerStep and compiled Step)
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var eagerModels = new FeedForwardNeuralNetwork<float>[2];
            var compiledModels = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                backends[rank].Initialize();

                using (var eagerCoord = new DistributedTapeCoordinator<float>(backends[rank], DistributedStrategy.DDP))
                {
                    var opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.05);
                    var model = CreateMlp(opt);
                    model.SetParameters(init.Clone());
                    model.DistributedCoordinator = eagerCoord;
                    eagerModels[rank] = model;
                    var layers = model.Layers.OfType<ITrainableLayer<float>>().ToList();
                    for (int s = 0; s < 2; s++)
                    {
                        TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
                        {
                            Layers = layers,
                            Input = StackRows(inputs, rank * 4, 4),
                            Target = StackRows(targets, rank * 4, 4),
                            Forward = x => model.ForwardForTraining(x),
                            ComputeLoss = (pred, y) => lossFn.ComputeTapeLoss(pred, y),
                            Optimizer = opt,
                            ModelGradientClip = 0.05,
                        }, model);
                    }

                    model.DistributedCoordinator = null;
                }

                using (var compCoord = new DistributedTapeCoordinator<float>(backends[rank], DistributedStrategy.DDP))
                {
                    var opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.05);
                    var model = CreateMlp(opt);
                    model.SetParameters(init.Clone());
                    model.DistributedCoordinator = compCoord;
                    compiledModels[rank] = model;
                    var stepper = TapeTrainingStepper<float>.ForOwner(model);
                    var layers = model.Layers.OfType<ITrainableLayer<float>>().ToList();
                    for (int s = 0; s < 2; s++)
                    {
                        stepper.Step(new FusedTrainingStepRequest<float>
                        {
                            Layers = layers,
                            Input = StackRows(inputs, rank * 4, 4),
                            Target = StackRows(targets, rank * 4, 4),
                            Forward = x => model.ForwardForTraining(x),
                            ComputeLoss = (pred, y) => lossFn.ComputeTapeLoss(pred, y),
                            Optimizer = opt,
                            ModelGradientClip = 0.05,
                        });
                    }

                    model.DistributedCoordinator = null;
                }
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.True(MaxAbsDiff(eagerModels[0].GetParameters(), eagerModels[1].GetParameters()) < 1e-6);
            Assert.True(MaxAbsDiff(expectedAfterEager, eagerModels[0].GetParameters()) < 1e-5,
                $"Direct TapeTrainingStepper.EagerStep 2-rank diverged from 1-rank by {MaxAbsDiff(expectedAfterEager, eagerModels[0].GetParameters())}.");
            Assert.True(MaxAbsDiff(compiledModels[0].GetParameters(), compiledModels[1].GetParameters()) < 1e-6);
            Assert.True(MaxAbsDiff(expectedAfterCompiled, compiledModels[0].GetParameters()) < 1e-5,
                $"Direct TapeTrainingStepper.Step 2-rank diverged from 1-rank by {MaxAbsDiff(expectedAfterCompiled, compiledModels[0].GetParameters())}.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (e) Mixed Precision on Streaming + Dynamic LossScaler Overflow Coordination

    [Theory(Timeout = 90000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO2)]
    public async Task MixedPrecision_OnStreaming_EngagesAndCoordinatesOverflowAcrossRanks(DistributedStrategy strategy)
    {
        var init = CreateInitialWeights(seed: 71);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 24, seed: 72);

        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var results = new AiModelResult<float, Tensor<float>, Tensor<float>>[2];
            var models = new FeedForwardNeuralNetwork<float>[2];

            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.01, enableClipping: true, maxGradNorm: 1.0);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                models[rank] = model;

                var mpConfig = new AiDotNet.MixedPrecision.MixedPrecisionConfig
                {
                    PrecisionType = MixedPrecisionType.FP16,
                    InitialLossScale = 512.0,
                    EnableDynamicScaling = true,
                    ScaleGrowthInterval = 4,
                };

                results[rank] = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 88,
                        MaxSteps = 6,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureMixedPrecision(mpConfig)
                    .ConfigureDistributedTraining(backends[rank], strategy)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            for (int r = 0; r < 2; r++)
            {
                Assert.True(results[r].MixedPrecisionEngaged, $"Rank {r}: MixedPrecisionEngaged should be true.");
                string mpStatus = Assert.IsType<string>(results[r].MixedPrecisionStatus);
                Assert.StartsWith("engaged:", mpStatus, StringComparison.Ordinal);
            }

            Assert.True(MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters()) < 1e-5);

            // Verify ZeRO2/FSDP single-shard overflow coordination: inject Inf ONLY into Rank 1's owned tail parameter
            // and verify BOTH Rank 0 and Rank 1 skip the update and back off LossScaler identically!
            var overflowBackends = CreateBackends(worldSize: 2, useSharedMemory: false);
            try
            {
                var steppedFlags = new bool[2];
                var scalesAfter = new double[2];
                var postWeights = new Vector<float>[2];

                var overflowTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
                {
                    overflowBackends[rank].Initialize();
                    using var coord = new DistributedTapeCoordinator<float>(overflowBackends[rank], DistributedStrategy.ZeRO2);
                    var opt = CreateAdamOptimizer(lr: 0.05);
                    var m = CreateMlp(opt);
                    m.SetParameters(init.Clone());
                    m.EnableMixedPrecision(new AiDotNet.MixedPrecision.MixedPrecisionConfig
                    {
                        PrecisionType = MixedPrecisionType.FP16,
                        InitialLossScale = 1024.0,
                        EnableDynamicScaling = true,
                        ScaleBackoffFactor = 0.5,
                    });

                    var prms = GetTrainableParameters(m);
                    coord.EnsureInitialParametersSynchronized(prms);
                    var (rw, _, _) = coord.SynchronizeStepMetadata(4, 1.0);
                    coord.BeginBackwardStep(prms, rw);

                    var grads = new Dictionary<Tensor<float>, Tensor<float>>();
                    for (int i = 0; i < prms.Count; i++)
                    {
                        var gArr = new float[prms[i].Length];
                        for (int k = 0; k < gArr.Length; k++)
                        {
                            gArr[k] = 1.0f;
                        }

                        // Poison ONLY the very last element (in Rank 1's shard) on Rank 1!
                        if (rank == 1 && i == prms.Count - 1)
                        {
                            gArr[gArr.Length - 1] = float.PositiveInfinity;
                        }

                        var gTensor = new Tensor<float>(prms[i].Shape.ToArray(), new Vector<float>(gArr));
                        grads[prms[i]] = gTensor;
                        coord.OnParameterGradientReady(prms[i], gTensor);
                    }

                    steppedFlags[rank] = coord.SynchronizeUnscaleClipAndStep(
                        prms,
                        grads,
                        opt,
                        m.ActiveMixedPrecisionContext,
                        restoreFp32Masters: null,
                        syncFp32MastersFromWorking: null,
                        regularizeGradients: null,
                        maxGradNorm: 1.0,
                        executeFullParameterStep: ctx => opt.Step(ctx));

                    scalesAfter[rank] = m.ActiveMixedPrecisionContext?.LossScaler?.Scale ?? -1.0;
                    postWeights[rank] = m.GetParameters();
                })).ToArray();

                await Task.WhenAll(overflowTasks);

                Assert.False(steppedFlags[0], "Rank 0 must skip step when Rank 1's ZeRO2 shard overflows.");
                Assert.False(steppedFlags[1], "Rank 1 must skip step when its ZeRO2 shard overflows.");
                Assert.Equal(512.0, scalesAfter[0], 6);
                Assert.Equal(512.0, scalesAfter[1], 6);
                Assert.Equal(0.0, MaxAbsDiff(init, postWeights[0]), 6);
                Assert.Equal(0.0, MaxAbsDiff(init, postWeights[1]), 6);
            }
            finally
            {
                ShutdownBackends(overflowBackends);
            }
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (f) Time-Based Auto-Checkpointing

    [Fact(Timeout = 90000)]
    public async Task TimeBasedAutoCheckpointing_SaveIntervalOnly_WritesCheckpointsWithoutRankHang()
    {
        var init = CreateInitialWeights(seed: 91);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 32, seed: 92);
        string ckptDir = Path.Combine(_tempRoot, "wallclock_ckpt");

        var backends = CreateBackends(worldSize: 2, useSharedMemory: true);
        try
        {
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.01);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());

                var ckptMgr = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
                ckptMgr.ConfigureAutoCheckpointing(new AutoCheckpointingOptions
                {
                    SaveFrequency = 0,
                    KeepLast = 8,
                    SaveOnImprovement = false,
                    MetricName = "loss",
                    MinimizeMetric = true,
                    SaveInterval = TimeSpan.FromMilliseconds(50),
                });

                // Skew Rank 1 slightly via sample delay so naive uncoordinated wall-clock checks would diverge!
                int delayMs = rank == 0 ? 18 : 25;

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4, sampleDelayMs: delayMs), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 1001,
                        MaxSteps = 8,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureCheckpointManager(ckptMgr)
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.ZeRO1)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.True(Directory.Exists(ckptDir), "Checkpoint directory was not created.");
            var inspector = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
            var checkpoints = inspector.ListCheckpoints();
            Assert.True(checkpoints.Count >= 1,
                "Expected >=1 checkpoint written purely from wall-clock SaveInterval (saveFrequency=0, saveOnImprovement=false).");

            var savedGlobalSteps = new List<long>();
            foreach (var meta in checkpoints)
            {
                var loaded = inspector.LoadCheckpoint(meta.CheckpointId);
                if (loaded?.Metadata is not null
                    && loaded.Metadata.TryGetValue("streaming.global_step", out object? rawStep)
                    && rawStep is not null)
                {
                    savedGlobalSteps.Add(Convert.ToInt64(rawStep, System.Globalization.CultureInfo.InvariantCulture));
                }
            }

            Assert.Contains(savedGlobalSteps, step => step > 0 && step < 8);
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (g) Cross-World-Size Checkpoint Resume

    [Theory(Timeout = 120000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO2)]
    public async Task CrossWorldSizeResume_TwoRanksToOneRank_MatchesUninterruptedSingleRank(DistributedStrategy strategy)
    {
        const int dataSeed = 4242;
        var init = CreateInitialWeights(seed: 135);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 32, seed: 246);
        WarmupStableDecayScheduler NewScheduler() =>
            new WarmupStableDecayScheduler(0.02, warmupSteps: 2, decayStartStep: 4, decaySteps: 4);

        // Uninterrupted 6-step 1-rank (B=8) ground truth
        var straightOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.5, scheduler: NewScheduler());
        var straightModel = CreateMlp(straightOpt);
        straightModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(straightModel)
            .ConfigureOptimizer(straightOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 6,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var expectedWeights = straightModel.GetParameters();

        // Phase 1: Train 3 steps on 2 ranks (B0=4, B1=4 -> GlobalBatch=8) and save checkpoint at step 3
        string ckptDir = Path.Combine(_tempRoot, $"resume_2to1_{strategy}");
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        Vector<float> step3Weights;
        try
        {
            var phase1Models = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.5, scheduler: NewScheduler());
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                phase1Models[rank] = model;

                var ckpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
                ckpt.ConfigureAutoCheckpointing(saveFrequency: 3, keepLast: 3, saveOnImprovement: false);

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = 3,
                        ResumeFromLatestCheckpoint = false,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureCheckpointManager(ckpt)
                    .ConfigureDistributedTraining(backends[rank], strategy)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);
            step3Weights = phase1Models[0].GetParameters();
        }
        finally
        {
            ShutdownBackends(backends);
        }

        Assert.True(MaxAbsDiff(step3Weights, expectedWeights) > 1e-3,
            "Step 3 weights must differ from step 6 weights for resume parity to be non-vacuous.");

        // Phase 2: Resume on 1 rank (B=8) from scrambled weights up to MaxSteps=6
        var scrambled = new Vector<float>(Enumerable.Repeat(0.25f, init.Length).ToArray());
        var resumeOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.5, scheduler: NewScheduler());
        var resumeModel = CreateMlp(resumeOpt);
        resumeModel.SetParameters(scrambled);

        var resumeCkpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
        resumeCkpt.ConfigureAutoCheckpointing(saveFrequency: 100, keepLast: 3, saveOnImprovement: false);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(resumeModel)
            .ConfigureOptimizer(resumeOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 6,
                ResumeFromLatestCheckpoint = true,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureCheckpointManager(resumeCkpt)
            .BuildAsync();

        Assert.True(MaxAbsDiff(expectedWeights, resumeModel.GetParameters()) < 1e-5,
            $"2-rank ({strategy}) -> 1-rank resume diverged from uninterrupted 1-rank run by {MaxAbsDiff(expectedWeights, resumeModel.GetParameters())}.");
        Assert.Equal(straightOpt.GetCurrentLearningRate(), resumeOpt.GetCurrentLearningRate(), 9);
    }

    [Theory(Timeout = 120000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.FSDP)]
    public async Task CrossWorldSizeResume_OneRankToTwoRanks_MatchesUninterruptedSingleRank(DistributedStrategy strategy)
    {
        const int dataSeed = 5353;
        var init = CreateInitialWeights(seed: 246);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 32, seed: 357);
        WarmupStableDecayScheduler NewScheduler() =>
            new WarmupStableDecayScheduler(0.02, warmupSteps: 2, decayStartStep: 4, decaySteps: 4);

        // Uninterrupted 6-step 1-rank (B=8) ground truth
        var straightOpt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.5, scheduler: NewScheduler());
        var straightModel = CreateMlp(straightOpt);
        straightModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(straightModel)
            .ConfigureOptimizer(straightOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 6,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var expectedWeights = straightModel.GetParameters();

        // Phase 1: Train 3 steps on 1 rank (B=8) and checkpoint at step 3
        string ckptDir = Path.Combine(_tempRoot, $"resume_1to2_{strategy}");
        var p1Opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.5, scheduler: NewScheduler());
        var p1Model = CreateMlp(p1Opt);
        p1Model.SetParameters(init.Clone());
        var p1Ckpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
        p1Ckpt.ConfigureAutoCheckpointing(saveFrequency: 3, keepLast: 3, saveOnImprovement: false);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(p1Model)
            .ConfigureOptimizer(p1Opt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 3,
                ResumeFromLatestCheckpoint = false,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureCheckpointManager(p1Ckpt)
            .BuildAsync();

        Assert.True(MaxAbsDiff(p1Model.GetParameters(), expectedWeights) > 1e-3);

        // Phase 2: Resume to step 6 on 2 UNEVEN ranks (B0=6, B1=2 -> GlobalBatch=8) from scrambled weights!
        int[] rankBatchSizes = { 6, 2 };
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var resumedModels = new FeedForwardNeuralNetwork<float>[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var scrambled = new Vector<float>(Enumerable.Repeat(-0.33f * (rank + 1), init.Length).ToArray());
                var opt = CreateAdamOptimizer(lr: 0.02, enableClipping: true, maxGradNorm: 0.5, scheduler: NewScheduler());
                var model = CreateMlp(opt);
                model.SetParameters(scrambled);
                resumedModels[rank] = model;

                var ckpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
                ckpt.ConfigureAutoCheckpointing(saveFrequency: 100, keepLast: 3, saveOnImprovement: false);

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: rankBatchSizes[rank]), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = 6,
                        ResumeFromLatestCheckpoint = true,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureCheckpointManager(ckpt)
                    .ConfigureDistributedTraining(backends[rank], strategy)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.True(MaxAbsDiff(resumedModels[0].GetParameters(), resumedModels[1].GetParameters()) < 1e-6);
            Assert.True(MaxAbsDiff(expectedWeights, resumedModels[0].GetParameters()) < 1e-5,
                $"1-rank -> 2-rank ({strategy}, 6+2) resume diverged from uninterrupted 1-rank run by {MaxAbsDiff(expectedWeights, resumedModels[0].GetParameters())}.");
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    #endregion

    #region (h) Adversarial & Edge-Case Regression Tests

    private sealed class CustomShardingConfigStub : IShardingConfiguration<float>
    {
        public CustomShardingConfigStub(ICommunicationBackend<float> backend, bool overlap, int bucketBytes)
        {
            CommunicationBackend = backend;
            OverlapCommunication = overlap;
            GradientBucketSizeBytes = bucketBytes;
        }

        public bool AutoSyncGradients => true;
        public ICommunicationBackend<float> CommunicationBackend { get; }
        public int MinimumParameterGroupSize => 1024;
        public bool EnableGradientCompression => false;
        public float LearningRate => 0.01f;
        public bool CpuOffloadOptimizer => false;
        public bool CpuOffloadGradients => false;
        public bool CpuOffloadParams => false;
        public bool OverlapCommunication { get; }
        public int GradientBucketSizeBytes { get; }
        public bool SyncBatchNorm => false;
    }

    private sealed class TensorMeanCenterTransformer : IDataTransformer<float, Tensor<float>, Tensor<float>>
    {
        private float[]? _fittedMean;

        public bool IsFitted => _fittedMean is not null;
        public int[]? ColumnIndices => null;
        public bool SupportsInverseTransform => true;
        public float[] FittedMean => _fittedMean is null ? Array.Empty<float>() : (float[])_fittedMean.Clone();

        public void Fit(Tensor<float> data)
        {
            if (data.Shape.Length < 2 || data.Shape[0] <= 0)
            {
                throw new InvalidOperationException("Expected 2D non-empty batch tensor to fit TensorMeanCenterTransformer.");
            }

            int rows = data.Shape[0];
            int cols = data.Length / rows;
            var mean = new float[cols];
            var span = data.AsSpan();
            for (int r = 0; r < rows; r++)
            {
                int rowOffset = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    mean[c] += span[rowOffset + c];
                }
            }

            float invRows = 1.0f / rows;
            for (int c = 0; c < cols; c++)
            {
                mean[c] *= invRows;
            }

            _fittedMean = mean;
        }

        public Tensor<float> Transform(Tensor<float> data)
        {
            if (_fittedMean is null)
            {
                throw new InvalidOperationException("TensorMeanCenterTransformer must be fitted before Transform.");
            }

            if (data.Length == 0)
            {
                return data;
            }

            int cols = _fittedMean.Length;
            var src = data.AsSpan();
            var dst = new float[data.Length];
            for (int i = 0; i < src.Length; i++)
            {
                dst[i] = src[i] - _fittedMean[i % cols];
            }

            return new Tensor<float>(data.Shape.ToArray(), new Vector<float>(dst));
        }

        public Tensor<float> FitTransform(Tensor<float> data)
        {
            Fit(data);
            return Transform(data);
        }

        public Tensor<float> InverseTransform(Tensor<float> data)
        {
            if (_fittedMean is null)
            {
                throw new InvalidOperationException("TensorMeanCenterTransformer must be fitted before InverseTransform.");
            }

            int cols = _fittedMean.Length;
            var src = data.AsSpan();
            var dst = new float[data.Length];
            for (int i = 0; i < src.Length; i++)
            {
                dst[i] = src[i] + _fittedMean[i % cols];
            }

            return new Tensor<float>(data.Shape.ToArray(), new Vector<float>(dst));
        }

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
            => inputFeatureNames ?? Array.Empty<string>();
    }

    private static FeedForwardNeuralNetwork<float> CreatePrimeDimensionMlp(
        IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>? optimizer = null,
        bool initializeWeights = true)
    {
        // Input=5, Hidden=2 (N < worldSize=3!), Output=1 (1-element bias < worldSize=3!; total params = 5*2 + 2 + 2*1 + 1 = 15, plus prime layer 7 -> 5*7+7+7*1+1 = 50 -> 50 % 3 != 0!)
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(5),
            new DenseLayer<float>(outputSize: 7, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: 2, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: 1, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 5,
            outputSize: 1,
            layers: layers);
        var net = new FeedForwardNeuralNetwork<float>(
            arch,
            optimizer: optimizer,
            lossFunction: new MeanSquaredErrorLoss<float>());
        if (initializeWeights)
        {
            _ = net.Predict(new Tensor<float>(new[] { 1, 5 }));
        }

        return net;
    }

    [Theory(Timeout = 90000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO1)]
    [InlineData(DistributedStrategy.ZeRO2)]
    [InlineData(DistributedStrategy.ZeRO3)]
    [InlineData(DistributedStrategy.FSDP)]
    public async Task NonDivisibleAndTinyParameters_ThreeRanksWithPrimeSizes_MatchSingleRank(DistributedStrategy strategy)
    {
        var probe = CreatePrimeDimensionMlp(CreateAdamOptimizer());
        int paramCount = probe.GetParameters().Length;
        Assert.NotEqual(0, paramCount % 3); // Strictly non-divisible by worldSize = 3, with 1-element and 2-element biases (< worldSize)!

        var rng = RandomHelper.CreateSeededRandom(314);
        var initArr = new float[paramCount];
        for (int i = 0; i < paramCount; i++)
        {
            initArr[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
        }

        var init = new Vector<float>(initArr);
        var inputs = new Tensor<float>[18];
        var targets = new Tensor<float>[18];
        for (int i = 0; i < 18; i++)
        {
            var x = new float[5];
            float y = 0.25f;
            for (int d = 0; d < 5; d++)
            {
                x[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
                y += (d % 2 == 0 ? 0.5f : -0.3f) * x[d];
            }

            inputs[i] = new Tensor<float>(new[] { 5 }, new Vector<float>(x));
            targets[i] = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { y }));
        }

        var singleOpt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 0.75);
        var singleModel = CreatePrimeDimensionMlp(singleOpt);
        singleModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(singleModel)
            .ConfigureOptimizer(singleOpt)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 6), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 707,
                MaxSteps = 4,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var expected = singleModel.GetParameters();

        var backends = CreateBackends(worldSize: 3, useSharedMemory: true);
        try
        {
            var rankModels = new FeedForwardNeuralNetwork<float>[3];
            var tasks = Enumerable.Range(0, 3).Select(rank => Task.Run(async () =>
            {
                var opt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 0.75);
                var model = CreatePrimeDimensionMlp(opt);
                model.SetParameters(init.Clone());
                rankModels[rank] = model;

                // Use tiny bucket size (32 bytes) so 1-element/2-element/prime-length tensors split across multiple buckets too!
                var customCfg = new CustomShardingConfigStub(backends[rank], overlap: true, bucketBytes: 32);

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 2), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = 707,
                        MaxSteps = 4,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], strategy, customCfg)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            for (int r = 0; r < 3; r++)
            {
                Assert.True(MaxAbsDiff(expected, rankModels[r].GetParameters()) < 1e-5,
                    $"3-rank {strategy} non-divisible parameters on rank {r} diverged from 1-rank by {MaxAbsDiff(expected, rankModels[r].GetParameters())}.");
            }
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    [Theory(Timeout = 90000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO1)]
    public async Task DdpAndZero1_SingleRankMixedPrecisionOverflow_SynchronizesSkipAcrossAllRanks(DistributedStrategy strategy)
    {
        var init = CreateInitialWeights(seed: 515);
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var steppedFlags = new bool[2];
            var scalesAfter = new double[2];
            var postWeights = new Vector<float>[2];

            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                backends[rank].Initialize();
                using var coord = new DistributedTapeCoordinator<float>(backends[rank], strategy);
                var opt = CreateAdamOptimizer(lr: 0.05);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());

                // Give Rank 1 a tiny InitialLossScale (0.25) so dividing float.MaxValue / 0.25 overflows to +Inf ONLY on Rank 1
                // during local unscale AFTER AllReduce, proving the !UseReduceScatter AllReduce(Max) overflow consensus!
                model.EnableMixedPrecision(new AiDotNet.MixedPrecision.MixedPrecisionConfig
                {
                    PrecisionType = MixedPrecisionType.FP16,
                    InitialLossScale = rank == 0 ? 4.0 : 0.25,
                    MinLossScale = 0.01,
                    EnableDynamicScaling = true,
                    ScaleBackoffFactor = 0.5,
                });

                var prms = GetTrainableParameters(model);
                coord.EnsureInitialParametersSynchronized(prms);
                var (rw, _, _) = coord.SynchronizeStepMetadata(4, 1.0);
                coord.BeginBackwardStep(prms, rw);

                var grads = new Dictionary<Tensor<float>, Tensor<float>>();
                for (int i = 0; i < prms.Count; i++)
                {
                    var gArr = new float[prms[i].Length];
                    for (int k = 0; k < gArr.Length; k++)
                    {
                        gArr[k] = i == 0 && k == 0 ? 2.0e38f : 1.0f;
                    }

                    var gTensor = new Tensor<float>(prms[i].Shape.ToArray(), new Vector<float>(gArr));
                    grads[prms[i]] = gTensor;
                    coord.OnParameterGradientReady(prms[i], gTensor);
                }

                steppedFlags[rank] = coord.SynchronizeUnscaleClipAndStep(
                    prms,
                    grads,
                    opt,
                    model.ActiveMixedPrecisionContext,
                    restoreFp32Masters: null,
                    syncFp32MastersFromWorking: null,
                    regularizeGradients: null,
                    maxGradNorm: 1.0,
                    executeFullParameterStep: ctx => opt.Step(ctx));

                scalesAfter[rank] = model.ActiveMixedPrecisionContext?.LossScaler?.Scale ?? -1.0;
                postWeights[rank] = model.GetParameters();
            })).ToArray();

            await Task.WhenAll(tasks);

            // Rank 0 local unscaled value was 2e38 / 4 = 5e37 (finite!), while Rank 1 unscaled value was 2e38 / 0.25 = +Inf.
            // Without AllReduce(Max) on !UseReduceScatter, Rank 0 would have stepped while Rank 1 skipped!
            Assert.False(steppedFlags[0], $"Rank 0 must skip {strategy} step when Rank 1 overflows during unscale.");
            Assert.False(steppedFlags[1], $"Rank 1 must skip {strategy} step when its unscaled gradient overflows.");
            Assert.Equal(2.0, scalesAfter[0], 6);
            Assert.Equal(0.125, scalesAfter[1], 6);
            Assert.Equal(0.0, MaxAbsDiff(init, postWeights[0]), 6);
            Assert.Equal(0.0, MaxAbsDiff(init, postWeights[1]), 6);
        }
        finally
        {
            ShutdownBackends(backends);
        }
    }

    // A rank's blocking handshake on a dedicated thread: a thread-pool task can start seconds late under a loaded run.
    private static Task OnOwnThread(Action rank)
        => Task.Factory.StartNew(rank, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

    [Fact(Timeout = 90000)]
    public async Task SharedMemory_CapacityMismatchBeforeRank0Publishes_AbortsRank0InsteadOfTimingOut()
    {
        // The race is in the Windows named-mapping path: a larger rank cannot open a smaller existing mapping.
        if (!System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
            return;

        string session = "shm_abort_order_" + Guid.NewGuid().ToString("N");
        using var r0 = new SharedMemoryCommunicationBackend<float>(0, 2, session, slotCapacityBytes: 64 * 1024, timeoutMilliseconds: 30_000);
        using var r1 = new SharedMemoryCommunicationBackend<float>(1, 2, session, slotCapacityBytes: 128 * 1024, timeoutMilliseconds: 30_000);

        // Rank 0's mapping exists but the session is not published yet: the window in which rank 1's abort used to be lost.
        using var unpublished = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateOrOpen(
            "Local\\AiDotNet_Shm_" + r0.SessionName,
            SharedMemoryCommunicationBackend<float>.SessionCapacityBytes(2, 64 * 1024),
            System.IO.MemoryMappedFiles.MemoryMappedFileAccess.ReadWrite);

        // Rank 0 starts only after rank 1 has read the unpublished header, so the test exercises that window rather than
        // depending on how soon rank 1's thread happens to run.
        var sawUnpublished = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        r1.UnpublishedSessionObserved = () => sawUnpublished.TrySetResult(true);
        var rank1 = OnOwnThread(() => Assert.Throws<InvalidOperationException>(() => r1.Initialize()));
        var first = await Task.WhenAny(sawUnpublished.Task, rank1, Task.Delay(20_000));
        Assert.True(first == sawUnpublished.Task, "rank 1 did not observe the unpublished session header within 20 s");
        // Rank 1 holds its abort until rank 0 publishes (a signal before that is wiped by rank 0's scrub).
        Assert.False(rank1.IsCompleted, "rank 1 gave up before rank 0 published the session, so rank 0 never learns of the mismatch");

        var watch = System.Diagnostics.Stopwatch.StartNew();
        var rank0Failure = await Record.ExceptionAsync(() => OnOwnThread(() => r0.Initialize()));
        await rank1;

        Assert.IsType<IOException>(rank0Failure);
        Assert.Contains("aborted", rank0Failure!.Message);
        Assert.True(watch.ElapsedMilliseconds < 10_000, $"rank 0 took {watch.ElapsedMilliseconds} ms to see the abort");
    }

    [Fact(Timeout = 90000)]
    public async Task SharedMemoryAndGlooBackends_HeaderValidationReceiveCountAndDynamicBroadcast()
    {
        // 1a. SharedMemory rejects Rank 1 requesting larger slotCapacityBytes than existing Rank 0 mapping
        string mismatchLargerSession = "shm_mismatch_lg_" + Guid.NewGuid().ToString("N");
        // Rank 0 gives its mapping up when its wait for rank 1 times out, and rank 1 then waits its whole timeout for a rank 0
        // that is gone. Rank 0 waited 10 s: when a loaded test run starved the thread pool, rank 1 started later than that
        // and timed out after 30 s. Both ranks now wait 30 s and run on their own threads (OnOwnThread).
        using (var r0 = new SharedMemoryCommunicationBackend<float>(0, 2, mismatchLargerSession, slotCapacityBytes: 64 * 1024, timeoutMilliseconds: 30_000))
        using (var r1 = new SharedMemoryCommunicationBackend<float>(1, 2, mismatchLargerSession, slotCapacityBytes: 128 * 1024, timeoutMilliseconds: 30_000))
        {
            var t0 = OnOwnThread(() => r0.Initialize());
            var t1 = OnOwnThread(() => Assert.Throws<InvalidOperationException>(() => r1.Initialize()));
            await t1;
            r0.Shutdown();
            try { await t0; } catch (Exception ex) when (ex is IOException or InvalidOperationException or TimeoutException) { }
        }

        // 1b. SharedMemory header validation rejects Rank 1 opening smaller slotCapacityBytes against existing Rank 0 mapping
        string mismatchSmallerSession = "shm_mismatch_sm_" + Guid.NewGuid().ToString("N");
        using (var r0 = new SharedMemoryCommunicationBackend<float>(0, 2, mismatchSmallerSession, slotCapacityBytes: 128 * 1024, timeoutMilliseconds: 30_000))
        // Rank 1 waits for rank 0's mapping before it can read the header, and rank 0 gives the mapping up when its own
        // wait for rank 1 times out: with 1.5 s each, a loaded machine let rank 0 time out and leave before rank 1
        // attached. Both waits now have slack; the mismatch is still detected as soon as rank 1 reads the header.
        using (var r1 = new SharedMemoryCommunicationBackend<float>(1, 2, mismatchSmallerSession, slotCapacityBytes: 64 * 1024, timeoutMilliseconds: 30_000))
        {
            var t0 = OnOwnThread(() => r0.Initialize());
            var t1 = OnOwnThread(() => Assert.Throws<InvalidOperationException>(() => r1.Initialize()));
            await t1;
            r0.Shutdown();
            try { await t0; } catch (Exception ex) when (ex is IOException or InvalidOperationException or TimeoutException) { }
        }

        // 2. SharedMemory Receive validates count == totalElements sent and aborts sender cleanly without hanging
        string countSession = "shm_count_" + Guid.NewGuid().ToString("N");
        using (var s0 = new SharedMemoryCommunicationBackend<float>(0, 2, countSession, slotCapacityBytes: 64 * 1024, timeoutMilliseconds: 30_000))
        using (var s1 = new SharedMemoryCommunicationBackend<float>(1, 2, countSession, slotCapacityBytes: 64 * 1024, timeoutMilliseconds: 30_000))
        {
            await Task.WhenAll(OnOwnThread(() => s0.Initialize()), OnOwnThread(() => s1.Initialize()));
            var sendTask = Task.Run(() => Assert.Throws<IOException>(() => s0.Send(new Vector<float>(new[] { 1f, 2f, 3f, 4f, 5f }), destinationRank: 1, tag: 9)));
            var recvTask = Task.Run(() => Assert.Throws<InvalidOperationException>(() => s1.Receive(sourceRank: 0, count: 3, tag: 9)));
            await Task.WhenAll(sendTask, recvTask);
            s0.Shutdown();
            s1.Shutdown();
        }

        // 3. GlooCommunicationBackend Broadcast dynamically sizes non-root destination when non-root passes empty Vector
        var listener = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        listener.Start();
        int freePort = ((System.Net.IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();

        // An explicit rendezvous: the process-wide AIDOTNET_MASTER_* variables are also set by tests in other,
        // parallel collections, and a port changed between this test's set and its Initialize sent the ranks to
        // different rendezvous (a 90 s hang).
        {
            var g0 = new GlooCommunicationBackend<float>(rank: 0, worldSize: 2) { MasterAddress = "127.0.0.1", MasterPort = freePort };
            var g1 = new GlooCommunicationBackend<float>(rank: 1, worldSize: 2) { MasterAddress = "127.0.0.1", MasterPort = freePort };
            try
            {
                await Task.WhenAll(Task.Run(() => g0.Initialize()), Task.Run(() => g1.Initialize()));

                Vector<float>? receivedOnRank1 = null;
                var b0 = Task.Run(() => g0.Broadcast(new Vector<float>(new[] { 10.5f, -3.25f, 7.0f, 42.0f }), root: 0));
                var b1 = Task.Run(() => { receivedOnRank1 = g1.Broadcast(new Vector<float>(0), root: 0); });
                await Task.WhenAll(b0, b1);

                var actual = Assert.IsType<Vector<float>>(receivedOnRank1);
                Assert.Equal(4, actual.Length);
                Assert.Equal(10.5f, actual[0], 6);
                Assert.Equal(-3.25f, actual[1], 6);
                Assert.Equal(7.0f, actual[2], 6);
                Assert.Equal(42.0f, actual[3], 6);
            }
            finally
            {
                g0.Shutdown();
                g1.Shutdown();
            }
        }
    }

    [Fact(Timeout = 60000)]
    public Task AutoCheckpointingOptions_MaximizeMetricAndCustomShardingInterface_BehaveAsConfigured()
    {
        // 1. Custom IShardingConfiguration<float> properties honored by DistributedTapeCoordinator
        var inMem = new InMemoryCommunicationBackend<float>(0, 1, "cfg_stub_" + Guid.NewGuid().ToString("N"));
        try
        {
            var customCfg = new CustomShardingConfigStub(inMem, overlap: false, bucketBytes: 4096);
            using var coord = new DistributedTapeCoordinator<float>(inMem, DistributedStrategy.DDP, customCfg);
            Assert.False(coord.OverlapCommunication);
            Assert.Equal(4096, coord.GradientBucketSizeBytes);
        }
        finally
        {
            inMem.Shutdown();
        }

        // 2. AutoCheckpointingOptions with MinimizeMetric = false saves ONLY when metric increases
        string maxDir = Path.Combine(_tempRoot, "maximize_ckpt");
        var opt = CreateAdamOptimizer(lr: 0.01);
        var model = CreateMlp(opt);
        var ckptMgr = new CheckpointManager<float, Tensor<float>, Tensor<float>>(maxDir);
        ckptMgr.ConfigureAutoCheckpointing(new AutoCheckpointingOptions
        {
            SaveFrequency = 0,
            KeepLast = 10,
            SaveOnImprovement = true,
            MetricName = "r2",
            MinimizeMetric = false,
        });

        string? id1 = ckptMgr.TryAutoSaveCheckpoint(
            model,
            opt,
            epoch: 0,
            step: 1,
            metrics: new Dictionary<string, float> { ["r2"] = 0.60f });
        Assert.NotNull(id1);

        // Lower value (0.45 < 0.60) is WORSE when MinimizeMetric = false -> must NOT save!
        string? id2 = ckptMgr.TryAutoSaveCheckpoint(
            model,
            opt,
            epoch: 0,
            step: 2,
            metrics: new Dictionary<string, float> { ["r2"] = 0.45f });
        Assert.Null(id2);

        // Higher value (0.82 > 0.60) is BETTER when MinimizeMetric = false -> MUST save!
        string? id3 = ckptMgr.TryAutoSaveCheckpoint(
            model,
            opt,
            epoch: 0,
            step: 3,
            metrics: new Dictionary<string, float> { ["r2"] = 0.82f });
        Assert.NotNull(id3);

        // 3. Shipped 4-param overload preserves caller's shouldMinimize argument on TryAutoSaveCheckpoint
        string legacyDir = Path.Combine(_tempRoot, "legacy_ckpt");
        var legacyMgr = new CheckpointManager<float, Tensor<float>, Tensor<float>>(legacyDir);
        legacyMgr.ConfigureAutoCheckpointing(saveFrequency: 0, keepLast: 10, saveOnImprovement: true, metricName: "acc");
        Assert.NotNull(legacyMgr.TryAutoSaveCheckpoint(
            model, opt, 0, 1, new Dictionary<string, float> { ["acc"] = 0.50f }, metricValue: 0.50, shouldMinimize: false));
        Assert.Null(legacyMgr.TryAutoSaveCheckpoint(
            model, opt, 0, 2, new Dictionary<string, float> { ["acc"] = 0.30f }, metricValue: 0.30, shouldMinimize: false));
        Assert.NotNull(legacyMgr.TryAutoSaveCheckpoint(
            model, opt, 0, 3, new Dictionary<string, float> { ["acc"] = 0.75f }, metricValue: 0.75, shouldMinimize: false));
        return Task.CompletedTask;
    }

    [Fact(Timeout = 90000)]
    public async Task DistributedPreprocessingPipeline_FitsIdenticallyAcrossRanksAndResumesCleanly()
    {
        const int dataSeed = 6161;
        var init = CreateInitialWeights(seed: 808);
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 32, seed: 909);
        // Shift inputs by a constant offset so mean-centering preprocessing has a large measurable effect!
        for (int i = 0; i < inputs.Length; i++)
        {
            var span = inputs[i].AsWritableSpan();
            for (int d = 0; d < span.Length; d++)
            {
                span[d] += 5.0f + 0.5f * d;
            }
        }

        var singleTransformer = new TensorMeanCenterTransformer();
        var singleOpt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 1.0);
        var singleModel = CreateMlp(singleOpt);
        singleModel.SetParameters(init.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(singleModel)
            .ConfigureOptimizer(singleOpt)
            .ConfigurePreprocessing(singleTransformer)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 6,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();
        var expectedWeights = singleModel.GetParameters();
        var expectedMean = singleTransformer.FittedMean;

        string ckptDir = Path.Combine(_tempRoot, "preproc_resume");
        var backends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var rankTransformers = new TensorMeanCenterTransformer[2];
            var tasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var transformer = new TensorMeanCenterTransformer();
                rankTransformers[rank] = transformer;
                var opt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 1.0);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());

                var ckpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
                ckpt.ConfigureAutoCheckpointing(saveFrequency: 3, keepLast: 3, saveOnImprovement: false);

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigurePreprocessing(transformer)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = 3,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureCheckpointManager(ckpt)
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(tasks);

            Assert.Equal(expectedMean.Length, rankTransformers[0].FittedMean.Length);
            for (int c = 0; c < expectedMean.Length; c++)
            {
                Assert.Equal(expectedMean[c], rankTransformers[0].FittedMean[c], 5);
                Assert.Equal(expectedMean[c], rankTransformers[1].FittedMean[c], 5);
            }
        }
        finally
        {
            ShutdownBackends(backends);
        }

        // Resume from step 3 to step 6 on a single rank with a fresh unfitted TensorMeanCenterTransformer:
        // must refit against the persisted initial global batch (seed + globalBatchSize) before skipping!
        var resumedTransformer = new TensorMeanCenterTransformer();
        var resumedOpt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 1.0);
        var resumedModel = CreateMlp(resumedOpt);
        resumedModel.SetParameters(new Vector<float>(Enumerable.Repeat(-0.2f, init.Length).ToArray()));
        var resumeCkpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
        resumeCkpt.ConfigureAutoCheckpointing(saveFrequency: 100, keepLast: 3, saveOnImprovement: false);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(resumedModel)
            .ConfigureOptimizer(resumedOpt)
            .ConfigurePreprocessing(resumedTransformer)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 8), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 6,
                ResumeFromLatestCheckpoint = true,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureCheckpointManager(resumeCkpt)
            .BuildAsync();

        for (int c = 0; c < expectedMean.Length; c++)
        {
            Assert.Equal(expectedMean[c], resumedTransformer.FittedMean[c], 5);
        }

        Assert.True(MaxAbsDiff(expectedWeights, resumedModel.GetParameters()) < 1e-5,
            $"Distributed preprocessing pipeline resume diverged by {MaxAbsDiff(expectedWeights, resumedModel.GetParameters())}.");

        // Also verify resuming the same checkpoint onto a 1-rank run with a DIFFERENT raw batchSize (2 vs 8)
        // uses the persisted fitBatchSize = 8 when refitting the fresh preprocessing transformer!
        var diffBatchTransformer = new TensorMeanCenterTransformer();
        var diffBatchOpt = CreateAdamOptimizer(lr: 0.015, enableClipping: true, maxGradNorm: 1.0);
        var diffBatchModel = CreateMlp(diffBatchOpt);
        var diffBatchCkpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
        diffBatchCkpt.ConfigureAutoCheckpointing(saveFrequency: 100, keepLast: 3, saveOnImprovement: false);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(diffBatchModel)
            .ConfigureOptimizer(diffBatchOpt)
            .ConfigurePreprocessing(diffBatchTransformer)
            .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 2), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = dataSeed,
                MaxSteps = 4,
                ResumeFromLatestCheckpoint = true,
            })
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureCheckpointManager(diffBatchCkpt)
            .BuildAsync();

        for (int c = 0; c < expectedMean.Length; c++)
        {
            Assert.Equal(expectedMean[c], diffBatchTransformer.FittedMean[c], 5);
        }

        // Also verify unseeded (Seed = null) 2-rank run broadcasts Rank 0's generated fit seed so both ranks
        // fit the exact same initial preprocessing statistics!
        var unseededBackends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var unseededRankTransformers = new TensorMeanCenterTransformer[2];
            var unseededTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var transformer = new TensorMeanCenterTransformer();
                unseededRankTransformers[rank] = transformer;
                var opt = CreateAdamOptimizer(lr: 0.01);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());

                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigurePreprocessing(transformer)
                    .ConfigureDataLoader(CreateStreamingLoader(inputs, targets, batchSize: 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = null,
                        MaxSteps = 2,
                    })
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(unseededBackends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
            })).ToArray();

            await Task.WhenAll(unseededTasks);
            for (int c = 0; c < unseededRankTransformers[0].FittedMean.Length; c++)
            {
                Assert.Equal(unseededRankTransformers[0].FittedMean[c], unseededRankTransformers[1].FittedMean[c], 5);
            }
        }
        finally
        {
            ShutdownBackends(unseededBackends);
        }
    }

    [Fact(Timeout = 90000)]
    public async Task DistributedCompiledLazyIdleRankAndReplayDisagreement_SynchronizesCleanlyAcrossRanks()
    {
        var (inputs, targets) = CreateSequenceClassificationDataset(sampleCount: 8, seed: 404);
        var lossFn = new CategoricalCrossEntropyLoss<float>();

        // 1. Lazy uninitialized Transformer where Rank 1 gets an empty batch on Step 1 (CR #19)
        var lazyBackends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var lazyModels = new Transformer<float>[2];
            var lazyTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                using var coord = new DistributedTapeCoordinator<float>(lazyBackends[rank], DistributedStrategy.DDP);
                var opt = CreateAdamOptimizer(lr: 0.01);
                var model = CreateLazyCanaryTransformer(seed: 1234 + rank); // Uninitialized lazy layers!
                model.DistributedCoordinator = coord;
                lazyModels[rank] = model;
                var stepper = TapeTrainingStepper<float>.ForOwner(model);
                var layers = model.Layers.OfType<ITrainableLayer<float>>().ToList();

                var step1In = rank == 0 ? StackRows(inputs, 0, 4) : new Tensor<float>(new[] { 0, 4 });
                var step1Tgt = rank == 0 ? StackRows(targets, 0, 4) : new Tensor<float>(new[] { 0, 8 });
                stepper.Step(new FusedTrainingStepRequest<float>
                {
                    Layers = layers,
                    Input = step1In,
                    Target = step1Tgt,
                    Forward = x => model.ForwardForTraining(x),
                    ComputeLoss = (pred, y) => lossFn.ComputeTapeLoss(pred, y),
                    Optimizer = opt,
                });

                model.DistributedCoordinator = null;
            })).ToArray();

            await Task.WhenAll(lazyTasks);
            Assert.True(lazyModels[0].GetParameters().Length > 0);
            Assert.Equal(lazyModels[0].GetParameters().Length, lazyModels[1].GetParameters().Length);
            Assert.True(MaxAbsDiff(lazyModels[0].GetParameters(), lazyModels[1].GetParameters()) < 1e-5);
        }
        finally
        {
            ShutdownBackends(lazyBackends);
        }

        // 2. Replay disagreement on Rank 0 ONLY aborts compiled replay across ALL ranks in lockstep (CR #23)
        var (mlpInputs, mlpTargets) = CreateRegressionDataset(sampleCount: 16, seed: 505);
        var mseLoss = new MeanSquaredErrorLoss<float>();
        var init = CreateInitialWeights(seed: 606);
        var replayBackends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var replayModels = new FeedForwardNeuralNetwork<float>[2];
            var lastStepFused = new bool[2];
            var sessionDisabled = new bool[2];

            var replayTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                using var coord = new DistributedTapeCoordinator<float>(replayBackends[rank], DistributedStrategy.DDP);
                var opt = CreateAdamOptimizer(lr: 0.01);
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                model.DistributedCoordinator = coord;
                replayModels[rank] = model;
                var stepper = TapeTrainingStepper<float>.ForOwner(model);
                var layers = model.Layers.OfType<ITrainableLayer<float>>().ToList();
                var engine = AiDotNetEngine.Current;
                int externalStepCounter = 0;

                for (int s = 0; s < 2; s++)
                {
                    externalStepCounter = s;
                    stepper.Step(new FusedTrainingStepRequest<float>
                    {
                        Layers = layers,
                        Input = StackRows(mlpInputs, rank * 4 + s * 2, 2),
                        Target = StackRows(mlpTargets, rank * 4 + s * 2, 2),
                        Forward = x =>
                        {
                            var pred = model.ForwardForTraining(x);
                            // Host-side branch active ONLY on Rank 0 when externalStepCounter > 0:
                            // compiled plan traced at s=0 misses the +5.0 shift at s=1 on Rank 0, while Rank 1 agrees!
                            if (rank == 0 && externalStepCounter > 0)
                            {
                                return engine.TensorAddScalar(pred, 5.0f);
                            }

                            return pred;
                        },
                        ComputeLoss = (pred, y) => mseLoss.ComputeTapeLoss(pred, y),
                        Optimizer = opt,
                        VerifyReplayAgreement = true,
                    });
                }

                lastStepFused[rank] = stepper.LastStepFused;
                sessionDisabled[rank] = stepper.Session.IsDisabled;
                model.DistributedCoordinator = null;
            })).ToArray();

            await Task.WhenAll(replayTasks);

            Assert.False(lastStepFused[0], "Rank 0 must fall back to eager on replay disagreement.");
            Assert.False(lastStepFused[1], "Rank 1 must also fall back to eager in lockstep when Rank 0 disagrees.");
            Assert.True(sessionDisabled[0]);
            Assert.True(sessionDisabled[1]);
            Assert.True(MaxAbsDiff(replayModels[0].GetParameters(), replayModels[1].GetParameters()) < 1e-6);
        }
        finally
        {
            ShutdownBackends(replayBackends);
        }
    }

    [Fact(Timeout = 90000)]
    public async Task NarrowFloatMetadataAndGlooScatter_PreserveExactLargeIntsSeedsAndShapesAcrossHalfAndFloat()
    {
        // 1. DistributedStreamingDataLoader<Half>: odd localBatchSize = 3001 (> Half's 2048 exact-integer ceiling)
        //    and multi-epoch unseeded shuffle seed synchronization (must never overflow to constant int.MinValue).
        string halfEnv = "half_meta_" + Guid.NewGuid().ToString("N");
        var halfBackends = new ICommunicationBackend<Half>[]
        {
            new InMemoryCommunicationBackend<Half>(0, 2, halfEnv),
            new InMemoryCommunicationBackend<Half>(1, 2, halfEnv),
        };
        try
        {
            const int oddLargeLocalBatch = 3001; // In IEEE-754 Half, 3001 rounds to 3000 without U7 chunking!
            var globalBatches = new int[2];
            var batchTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                var inner = new StreamingDataLoader<Half, int, int>(
                    sampleCount: 16,
                    sampleReader: (idx, _) => Task.FromResult((idx, idx)),
                    batchSize: oddLargeLocalBatch,
                    prefetchCount: 1,
                    numWorkers: 1);
                var distLoader = new DistributedStreamingDataLoader<Half, int, int>(inner, halfBackends[rank]);
                globalBatches[rank] = distLoader.GlobalBatchSize;
            })).ToArray();
            await Task.WhenAll(batchTasks);
            Assert.Equal(oddLargeLocalBatch * 2, globalBatches[0]);
            Assert.Equal(oddLargeLocalBatch * 2, globalBatches[1]);

            const int sampleCount = 32;
            const int epochs = 4;
            var rankEpochOrders = new int[2][][];
            var epochTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var inner = new StreamingDataLoader<Half, int, int>(
                    sampleCount: sampleCount,
                    sampleReader: (idx, _) => Task.FromResult((idx, idx)),
                    batchSize: 8,
                    prefetchCount: 1,
                    numWorkers: 1);
                var distLoader = new DistributedStreamingDataLoader<Half, int, int>(inner, halfBackends[rank]);
                await distLoader.LoadAsync();
                var perEpoch = new int[epochs][];
                for (int ep = 0; ep < epochs; ep++)
                {
                    var seen = new List<int>(sampleCount / 2);
                    foreach (var (ins, _) in distLoader.GetBatches(shuffle: true, dropLast: false, seed: null))
                    {
                        seen.AddRange(ins);
                    }

                    perEpoch[ep] = seen.ToArray();
                }

                rankEpochOrders[rank] = perEpoch;
            })).ToArray();
            await Task.WhenAll(epochTasks);

            bool sawDistinctShuffleAcrossEpochs = false;
            int[]? firstGlobalOrder = null;
            for (int ep = 0; ep < epochs; ep++)
            {
                var combined = rankEpochOrders[0][ep].Concat(rankEpochOrders[1][ep]).ToArray();
                Assert.Equal(sampleCount, combined.Length);
                Assert.Equal(sampleCount, combined.Distinct().Count());
                if (firstGlobalOrder is null)
                {
                    firstGlobalOrder = combined;
                }
                else if (!firstGlobalOrder.SequenceEqual(combined))
                {
                    sawDistinctShuffleAcrossEpochs = true;
                }
            }

            Assert.True(
                sawDistinctShuffleAcrossEpochs,
                "Unseeded DistributedStreamingDataLoader<Half> produced identical shuffle permutations across all 4 epochs.");

            // 2. DistributedTapeCoordinator<Half>.CoordinateLazyWarmupShapes with dimensions > 65504 (Half max finite)
            var resolvedInShapes = new int[]?[2];
            var resolvedTgtShapes = new int[]?[2];
            var shapeTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                using var coord = new DistributedTapeCoordinator<Half>(halfBackends[rank], DistributedStrategy.DDP);
                bool ok = coord.CoordinateLazyWarmupShapes(
                    localNeedsWarmup: rank == 0,
                    localInputShape: rank == 1 ? new[] { 3, 100_003 } : null,
                    localTargetShape: rank == 1 ? new[] { 3, 70_009 } : null,
                    out var donorIn,
                    out var donorTgt);
                Assert.True(ok);
                resolvedInShapes[rank] = donorIn;
                resolvedTgtShapes[rank] = donorTgt;
            })).ToArray();
            await Task.WhenAll(shapeTasks);
            for (int r = 0; r < 2; r++)
            {
                Assert.Equal(new[] { 3, 100_003 }, resolvedInShapes[r]);
                Assert.Equal(new[] { 3, 70_009 }, resolvedTgtShapes[r]);
            }
        }
        finally
        {
            foreach (var b in halfBackends)
            {
                if (b.IsInitialized) b.Shutdown();
            }
        }

        // 3. GlooCommunicationBackend<Half>.Scatter with odd chunkSize = 3001 (> Half's 2048 exact-integer ceiling)
        var listener = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        listener.Start();
        int freePort = ((System.Net.IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();

        // An explicit rendezvous (see the dynamic-broadcast test): not the process-wide AIDOTNET_MASTER_* variables.
        {
            const int scatterChunk = 3001;
            var fullScatterPayload = new Half[scatterChunk * 2];
            for (int i = 0; i < fullScatterPayload.Length; i++)
            {
                fullScatterPayload[i] = (Half)((i % 97) * 0.25f - 6.0f);
            }

            var g0 = new GlooCommunicationBackend<Half>(rank: 0, worldSize: 2) { MasterAddress = "127.0.0.1", MasterPort = freePort };
            var g1 = new GlooCommunicationBackend<Half>(rank: 1, worldSize: 2) { MasterAddress = "127.0.0.1", MasterPort = freePort };
            try
            {
                await Task.WhenAll(Task.Run(() => g0.Initialize()), Task.Run(() => g1.Initialize()));
                Vector<Half>? sOut0 = null;
                Vector<Half>? sOut1 = null;
                await Task.WhenAll(
                    Task.Run(() => { sOut0 = g0.Scatter(new Vector<Half>(fullScatterPayload), root: 0); }),
                    Task.Run(() => { sOut1 = g1.Scatter(new Vector<Half>(0), root: 0); }));

                var r0 = Assert.IsType<Vector<Half>>(sOut0);
                var r1 = Assert.IsType<Vector<Half>>(sOut1);
                Assert.Equal(scatterChunk, r0.Length);
                Assert.Equal(scatterChunk, r1.Length);
                for (int i = 0; i < scatterChunk; i++)
                {
                    Assert.Equal(fullScatterPayload[i], r0[i]);
                    Assert.Equal(fullScatterPayload[scatterChunk + i], r1[i]);
                }
            }
            finally
            {
                g0.Shutdown();
                g1.Shutdown();
            }
        }
    }

    [Fact(Timeout = 90000)]
    public async Task FileBackedShmMismatchCoordinatorDisposalAndNoneStrategyScheduler_BehaveDeterministically()
    {
        // 1. File-backed SharedMemoryCommunicationBackend where Rank 0 creates a larger backing file (128 KiB slot)
        //    and Rank 1 opens with a smaller slotCapacityBytes (64 KiB): Rank 1 must map Math.Max(fileLen, totalCap),
        //    validate the session header, signal GlobalAbortFlagOffset, and fail fast with InvalidOperationException
        //    (never ArgumentOutOfRangeException from CreateFromFile, and never stranding Rank 0 until timeout).
        string fbSession = "fb_mismatch_" + Guid.NewGuid().ToString("N");
        string shmDir = Directory.Exists("/dev/shm") ? "/dev/shm" : Path.GetTempPath();
        string expectedFile = Path.Combine(shmDir, $"aidotnet_shm_{fbSession}.bin");
        using (var fb0 = new SharedMemoryCommunicationBackend<float>(
            0, 2, fbSession, slotCapacityBytes: 128 * 1024, timeoutMilliseconds: 20_000, forceFileBacked: true))
        using (var fb1 = new SharedMemoryCommunicationBackend<float>(
            1, 2, fbSession, slotCapacityBytes: 64 * 1024, timeoutMilliseconds: 20_000, forceFileBacked: true))
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var t0 = Task.Run(() =>
            {
                var ex0 = Record.Exception(() => fb0.Initialize());
                Assert.True(
                    ex0 is IOException or InvalidOperationException,
                    $"Expected IOException or InvalidOperationException on Rank 0, got {ex0?.GetType().FullName}: {ex0?.Message}");
            });
            while (sw.ElapsedMilliseconds < 2_000 && (!File.Exists(expectedFile) || new FileInfo(expectedFile).Length == 0))
            {
                await Task.Delay(5);
            }

            var t1 = Task.Run(() => Assert.Throws<InvalidOperationException>(() => fb1.Initialize()));
            await Task.WhenAll(t0, t1);
            Assert.True(sw.ElapsedMilliseconds < 10_000, $"File-backed SHM abort took too long: {sw.ElapsedMilliseconds} ms.");
        }

        // 2. ZeRO-2 DistributedTapeCoordinator _ownedParamShard / _shardGradTensor / _persistentGradSlots resize + Dispose
        var (inputs, targets) = CreateRegressionDataset(sampleCount: 16, seed: 707);
        var mseLoss = new MeanSquaredErrorLoss<float>();
        var zeroBackends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var resizeTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                var coord = new DistributedTapeCoordinator<float>(zeroBackends[rank], DistributedStrategy.ZeRO2);
                var opt = CreateAdamOptimizer(lr: 0.01);
                var smallModel = CreateMlp(opt);
                var largeLayers = new List<ILayer<float>>
                {
                    new InputLayer<float>(InDim),
                    new DenseLayer<float>(outputSize: HiddenDim * 2, activationFunction: new ReLUActivation<float>()),
                    new DenseLayer<float>(outputSize: OutDim, activationFunction: new IdentityActivation<float>()),
                };
                var largeArch = new NeuralNetworkArchitecture<float>(
                    inputType: InputType.OneDimensional,
                    taskType: NeuralNetworkTaskType.Regression,
                    inputSize: InDim,
                    outputSize: OutDim,
                    layers: largeLayers);
                var largeModel = new FeedForwardNeuralNetwork<float>(
                    largeArch,
                    optimizer: opt,
                    lossFunction: mseLoss);
                _ = largeModel.Predict(new Tensor<float>(new[] { 1, InDim }));

                // Step on smallModel (initializes _ownedParamShard & _shardGradTensor), then largeModel (triggers resize & old shard disposal)
                foreach (var activeModel in new[] { smallModel, largeModel })
                {
                    activeModel.DistributedCoordinator = coord;
                    TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
                    {
                        Layers = activeModel.Layers.OfType<ITrainableLayer<float>>().ToList(),
                        Input = StackRows(inputs, rank * 2, 2),
                        Target = StackRows(targets, rank * 2, 2),
                        Forward = x => activeModel.ForwardForTraining(x),
                        ComputeLoss = (pred, y) => mseLoss.ComputeTapeLoss(pred, y),
                        Optimizer = opt,
                    }, activeModel);
                    activeModel.DistributedCoordinator = null;
                }

                // Exercise _persistentGradSlots resize on a parameter tensor key whose slot is queried before Dispose
                var pKey = largeModel.Layers.OfType<ITrainableLayer<float>>()
                    .First(l => l.GetTrainableParameters().Count > 0)
                    .GetTrainableParameters()[0];
                var slot = coord.GetOrCreateGradientSlot(pKey);
                Assert.Equal(pKey.Length, slot.Length);

                coord.Dispose();
                Assert.Throws<ObjectDisposedException>(() => coord.SynchronizeStepMetadata(1L, 0.5));
            })).ToArray();
            await Task.WhenAll(resizeTasks);
        }
        finally
        {
            ShutdownBackends(zeroBackends);
        }

        // 3. DistributedStrategy.None in TapeTrainingStepper must step the LR scheduler ONCE per step (never double-step)
        var init = CreateInitialWeights(seed: 8080);
        WarmupStableDecayScheduler MakeSched() =>
            new WarmupStableDecayScheduler(0.08, warmupSteps: 4, decayStartStep: 8, decaySteps: 8);

        var refOpt = CreateAdamOptimizer(lr: 0.08, enableClipping: true, maxGradNorm: 0.5, scheduler: MakeSched());
        var refModel = CreateMlp(refOpt);
        refModel.SetParameters(init.Clone());
        refModel.SetBaseTrainOptimizer(refOpt);
        var refLayers = refModel.Layers.OfType<ITrainableLayer<float>>().ToList();

        // Step 1 (eager 8 rows), Step 2 (eager 4 rows), Step 3 (accumulated 2x4 rows)
        TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
        {
            Layers = refLayers,
            Input = StackRows(inputs, 0, 8),
            Target = StackRows(targets, 0, 8),
            Forward = x => refModel.ForwardForTraining(x),
            ComputeLoss = (pred, y) => mseLoss.ComputeTapeLoss(pred, y),
            Optimizer = refOpt,
            ModelGradientClip = 0.5,
        }, refModel);
        double expectedLrStep1 = refOpt.GetCurrentLearningRate();

        TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
        {
            Layers = refLayers,
            Input = StackRows(inputs, 8, 4),
            Target = StackRows(targets, 8, 4),
            Forward = x => refModel.ForwardForTraining(x),
            ComputeLoss = (pred, y) => mseLoss.ComputeTapeLoss(pred, y),
            Optimizer = refOpt,
            ModelGradientClip = 0.5,
        }, refModel);
        double expectedLrStep2 = refOpt.GetCurrentLearningRate();

        refModel.FusedSession.IsDisabled = true;
        refModel.TrainWithGradientAccumulation(StackRows(inputs, 0, 8), StackRows(targets, 0, 8), batchSize: 4);
        double expectedLrStep3 = refOpt.GetCurrentLearningRate();

        var noneBackends = CreateBackends(worldSize: 2, useSharedMemory: false);
        try
        {
            var rankStepLrs = new double[2][];
            var rankFinalParams = new Vector<float>[2];
            var noneTasks = Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                using var coord = new DistributedTapeCoordinator<float>(noneBackends[rank], DistributedStrategy.None);
                var opt = CreateAdamOptimizer(lr: 0.08, enableClipping: true, maxGradNorm: 0.5, scheduler: MakeSched());
                var model = CreateMlp(opt);
                model.SetParameters(init.Clone());
                model.SetBaseTrainOptimizer(opt);
                model.FusedSession.IsDisabled = true;
                model.DistributedCoordinator = coord;
                var layers = model.Layers.OfType<ITrainableLayer<float>>().ToList();

                // Step 1: active on both ranks (4 + 4 = 8 rows)
                TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
                {
                    Layers = layers,
                    Input = StackRows(inputs, rank * 4, 4),
                    Target = StackRows(targets, rank * 4, 4),
                    Forward = x => model.ForwardForTraining(x),
                    ComputeLoss = (pred, y) => mseLoss.ComputeTapeLoss(pred, y),
                    Optimizer = opt,
                    ModelGradientClip = 0.5,
                }, model);
                double lr1 = opt.GetCurrentLearningRate();

                // Step 2: Rank 0 active (4 rows), Rank 1 idle (0 rows — exercises idleStepped path)
                TapeTrainingStepper<float>.EagerStep(new FusedTrainingStepRequest<float>
                {
                    Layers = layers,
                    Input = rank == 0 ? StackRows(inputs, 8, 4) : new Tensor<float>(new[] { 0, InDim }),
                    Target = rank == 0 ? StackRows(targets, 8, 4) : new Tensor<float>(new[] { 0, OutDim }),
                    Forward = x => model.ForwardForTraining(x),
                    ComputeLoss = (pred, y) => mseLoss.ComputeTapeLoss(pred, y),
                    Optimizer = opt,
                    ModelGradientClip = 0.5,
                }, model);
                double lr2 = opt.GetCurrentLearningRate();

                // Step 3: Gradient accumulation (2 micro-batches of 2 rows per rank = 8 rows global)
                model.TrainWithGradientAccumulation(
                    StackRows(inputs, rank * 4, 4),
                    StackRows(targets, rank * 4, 4),
                    batchSize: 2);
                double lr3 = opt.GetCurrentLearningRate();

                rankStepLrs[rank] = new[] { lr1, lr2, lr3 };
                rankFinalParams[rank] = model.GetParameters();
                model.DistributedCoordinator = null;
            })).ToArray();
            await Task.WhenAll(noneTasks);

            for (int r = 0; r < 2; r++)
            {
                Assert.Equal(expectedLrStep1, rankStepLrs[r][0], 9);
                Assert.Equal(expectedLrStep2, rankStepLrs[r][1], 9);
                Assert.Equal(expectedLrStep3, rankStepLrs[r][2], 9);
            }

            Assert.True(MaxAbsDiff(rankFinalParams[0], rankFinalParams[1]) < 1e-6);
            Assert.True(MaxAbsDiff(refModel.GetParameters(), rankFinalParams[0]) < 1e-5);
        }
        finally
        {
            ShutdownBackends(noneBackends);
        }
    }

    #endregion
}
