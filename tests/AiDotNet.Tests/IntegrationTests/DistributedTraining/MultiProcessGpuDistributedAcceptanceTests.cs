using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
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
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;
using Xunit.Abstractions;
#if NET8_0_OR_GREATER
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
#endif

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// Multi-process, multi-GPU acceptance tests and real wall-clock throughput benchmarks for
/// distributed training across separate OS processes on heterogeneous NVIDIA GPUs
/// (<c>GPU 0 = RTX 3080</c> 12 GB, <c>GPU 1 = RTX 3090</c> 24 GB).
/// </summary>
[Collection("SequentialMultiProcessGpuDistributed")]
public sealed partial class MultiProcessGpuDistributedAcceptanceTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _workerEvidenceDirectory;
    private readonly string _tempRoot = Path.Combine(
        Path.GetTempPath(),
        "aidotnet-mp-gpu-" + Guid.NewGuid().ToString("N"));

    public MultiProcessGpuDistributedAcceptanceTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_tempRoot);
        var ledger = Environment.GetEnvironmentVariable("AIDOTNET_DDP_ACCEPTANCE_OUT");
        _workerEvidenceDirectory = string.IsNullOrWhiteSpace(ledger)
            ? _tempRoot
            : Path.Combine(ledger, Path.GetFileName(_tempRoot));
        Directory.CreateDirectory(_workerEvidenceDirectory);
    }

    // Every worker process this instance started and has not yet disposed. The CPU tests bound their total running
    // time with ArmWorkerBudget; when the budget runs out the watchdog kills whatever is still alive. It fires on a
    // timer thread, so the workers die even when xunit has already abandoned the test task on its own timeout,
    // which runs none of the test's disposals.
    private readonly object _startedWorkersLock = new();
    private readonly List<Process> _startedWorkers = new();
    private Stopwatch? _workerBudgetClock;
    private TimeSpan _workerBudget;
    private Timer? _workerWatchdog;

    private void ArmWorkerBudget(TimeSpan budget)
    {
        _workerBudget = budget;
        _workerBudgetClock = Stopwatch.StartNew();
        _workerWatchdog = new Timer(
            _ => KillStartedWorkers(),
            null,
            budget + TimeSpan.FromSeconds(10),
            Timeout.InfiniteTimeSpan);
    }

    /// <summary>The time a phase may wait: its own limit, or what is left of the test's budget if that is less.</summary>
    private TimeSpan PhaseTimeout(TimeSpan phaseLimit)
    {
        if (_workerBudgetClock is null)
        {
            return phaseLimit;
        }

        TimeSpan remaining = _workerBudget - _workerBudgetClock.Elapsed;
        if (remaining <= TimeSpan.Zero)
        {
            throw new TimeoutException(
                $"The test used its whole worker budget of {_workerBudget.TotalSeconds:F0}s before this phase started.");
        }

        return remaining < phaseLimit ? remaining : phaseLimit;
    }

    private void KillStartedWorkers()
    {
        Process[] workers;
        lock (_startedWorkersLock)
        {
            workers = _startedWorkers.ToArray();
            _startedWorkers.Clear();
        }

        foreach (Process worker in workers)
        {
            try
            {
                if (!worker.HasExited)
                {
#if NET8_0_OR_GREATER
                    worker.Kill(entireProcessTree: true);
#else
                    worker.Kill();
#endif
                }
            }
            catch (InvalidOperationException ex)
            {
                // The process exited, or its handle was disposed, between the snapshot and the kill.
                Trace.TraceInformation($"A worker process was already gone when the test tried to kill it: {ex.Message}");
            }
            catch (System.ComponentModel.Win32Exception ex)
            {
                Trace.TraceWarning($"A worker process could not be killed: {ex}");
            }
        }
    }

    public void Dispose()
    {
        _workerWatchdog?.Dispose();
        KillStartedWorkers();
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

#if NET8_0_OR_GREATER

    #region Worker Specification & Result DTOs

    public sealed class WorkerSpec
    {
        public string Mode { get; set; } = "StreamingTrain"; // "StreamingTrain" or "Benchmark4LayerMlp"
        public string BackendKind { get; set; } = "SharedMemory"; // "SharedMemory", "GlooTcp", "SingleProcess"
        public int Rank { get; set; }
        public int WorldSize { get; set; } = 1;
        public string SessionName { get; set; } = "aidotnet_mp_test";
        public int MasterPort { get; set; } = 29500;
        public string Strategy { get; set; } = "DDP";
        public bool UseGpu { get; set; } = true;
        public GpuDeviceType DeviceType { get; set; } = GpuDeviceType.CUDA;
        public int PhysicalGpuIndex { get; set; }
        public int SampleCount { get; set; } = 32;
        public int LocalBatchSize { get; set; } = 8;
        public long MaxSteps { get; set; } = 8;
        public int DataSeed { get; set; } = 2026;
        public int InitWeightSeed { get; set; } = 77;
        public bool UseScrambledInit { get; set; }
        public int SampleDelayMs { get; set; }

        /// <summary>
        /// When set, the worker stops reading samples as soon as a checkpoint is on disk: it writes
        /// "<c>marker</c>.rank<c>N</c>" and waits until "<c>marker</c>.release" exists. A test uses it to kill a rank
        /// at a known point of the run instead of racing the run's own speed.
        /// </summary>
        public string? HoldAfterFirstCheckpointMarker { get; set; }
        public string? CheckpointDir { get; set; }
        public int SaveFrequency { get; set; }
        public bool ResumeFromCheckpoint { get; set; }
        public int GradientBucketSizeBytes { get; set; } = 25 * 1024 * 1024;
        public bool OverlapCommunication { get; set; } = true;
        public int GlobalBatchSizeForBenchmark { get; set; } = 64;
        public int WarmupSteps { get; set; } = 5;
        public int TimedSteps { get; set; } = 30;
        public int[] BenchmarkSeeds { get; set; } = new[] { 101, 202, 303 };
        public bool DisableFusedSession { get; set; } = false;
        // Runs Benchmark4LayerMlp in double (the parity arm) from the same FP32 weights and batches widened exactly.
        public bool Float64 { get; set; }
        // A CUDA_VISIBLE_DEVICES value (a GPU UUID) for the worker in place of PhysicalGpuIndex.
        public string? CudaVisibleDevicesOverride { get; set; }
        // Runs the DDP optimizer update inside the compiled plan (DataParallelUpdateInCompiledPlan in the worker).
        public bool CompiledUpdate { get; set; }
        // Mixed precision (the library default: FP16 matmuls, dynamic loss scaling).
        public bool MixedPrecision { get; set; }
        public bool CaptureRankInvariantSteps { get; set; }
        public bool RankInvariantGradients { get; set; }
        public string ResultPath { get; set; } = string.Empty;
    }

    public sealed class BenchmarkSeedRecord
    {
        public int Seed { get; set; }
        public int Rank { get; set; }
        public int LocalBatchSize { get; set; }
        public int GlobalBatchSize { get; set; }
        public int ParamCount { get; set; }
        public double[] StepMs { get; set; } = Array.Empty<double>();
        public double[] CommMs { get; set; } = Array.Empty<double>();
        public double[] ExposedCommMs { get; set; } = Array.Empty<double>();
        public double[] CommShare { get; set; } = Array.Empty<double>();
        public double[] ThroughputSamplesPerSec { get; set; } = Array.Empty<double>();
        public double FirstLoss { get; set; }
        public double LastLoss { get; set; }

        // Global loss of every step, warmup included, so a parity mismatch can be traced to its first step.
        public double[] Losses { get; set; } = Array.Empty<double>();
    }

    public sealed class WorkerResult
    {
        public bool Succeeded { get; set; }
        public int ProcessId { get; set; }
        public int Rank { get; set; }
        public string EngineName { get; set; } = string.Empty;
        public bool SupportsGpu { get; set; }
        public string CudaVisibleDevices { get; set; } = string.Empty;
        public float[] FinalWeights { get; set; } = Array.Empty<float>();
        public double InitialMse { get; set; }
        public double FinalMse { get; set; }
        public double FinalLearningRate { get; set; }
        public string? ExceptionType { get; set; }
        public string? ExceptionChainTypes { get; set; }
        public string? ExceptionMessage { get; set; }
        public List<BenchmarkSeedRecord> BenchmarkRecords { get; set; } = new();
        public long CompiledUpdateSteps { get; set; }
        public string? FusedMissReason { get; set; }
        public float LossScale { get; set; }
        public long OverflowSteps { get; set; }
        public long GradientExchanges { get; set; }
        public long UpdateGraphLaunches { get; set; }
        public bool SplitStepGraph { get; set; }
        public bool DeterministicMode { get; set; }
        public List<RankInvariantStep> RankInvariantSteps { get; set; } = new();
    }

    #endregion

    #region Child Worker Entrypoint (Executed Inside Spawned OS Process)

    /// <summary>
    /// Entrypoint invoked inside each isolated child <c>dotnet</c> process spawned by
    /// <see cref="StartWorkerProcess"/>. Never called directly during normal in-process xUnit discovery.
    /// </summary>
    public static async Task<int> RunChildWorkerFromSpecAsync(string specPath)
    {
        string specJson = File.ReadAllText(specPath);
        var spec = JsonConvert.DeserializeObject<WorkerSpec>(specJson)
            ?? throw new InvalidOperationException("Failed to deserialize WorkerSpec.");

        var result = new WorkerResult
        {
            ProcessId = Process.GetCurrentProcess().Id,
            Rank = spec.Rank,
            CudaVisibleDevices = Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES") ?? string.Empty,
        };

        try
        {
            if (spec.UseGpu)
            {
                // TestAssemblyDeterminismInit.[ModuleInitializer] sets AIDOTNET_DISABLE_GPU="1" when AiDotNetTests.dll loads;
                // clear it inside this isolated child GPU worker process so AutoDetectAndConfigureGpu binds CUDA_VISIBLE_DEVICES.
                Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
                if (spec.Mode == "Benchmark4LayerMlp")
                {
                    AiDotNetEngine.SetDeterministicMode(false);
                    // The PyTorch DDP baseline (bench_pytorch_ddp_gloo.py) runs strict FP32 GEMMs (allow_tf32=False), so the
                    // FP32 arms are timed on the same arithmetic. TF32 GEMMs, on by default on Ampere+, round each product
                    // to a 10-bit mantissa. cuBLAS reads the switch when the backend is created, so set it before that.
                    AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.AllowTf32 = false;
                    AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism =
                        Math.Max(1, Environment.ProcessorCount / Math.Max(1, spec.WorldSize));
                }
            }

            if (spec.Mode == "Benchmark4LayerMlp")
            {
                if (spec.Float64)
                {
                    RunFourLayerMlpBenchmarkWorker<double>(spec, result);
                }
                else
                {
                    RunFourLayerMlpBenchmarkWorker<float>(spec, result);
                }
            }
            else
            {
                await RunStreamingTrainWorkerAsync(spec, result).ConfigureAwait(false);
            }

            result.Succeeded = true;
            WriteWorkerResult(spec.ResultPath, result);
            return 0;
        }
        catch (Exception ex)
        {
            result.Succeeded = false;
            result.ExceptionType = ex.GetType().FullName;
            result.ExceptionChainTypes = CollectExceptionTypes(ex);
            result.ExceptionMessage = ex.ToString();
            WriteWorkerResult(spec.ResultPath, result);
            return 2;
        }
    }

    private static string CollectExceptionTypes(Exception ex)
    {
        var names = new List<string>();
        var stack = new Stack<Exception>();
        stack.Push(ex);
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            names.Add(cur.GetType().FullName ?? cur.GetType().Name);
            if (cur.InnerException is not null)
            {
                stack.Push(cur.InnerException);
            }

            if (cur is AggregateException agg)
            {
                foreach (var inner in agg.InnerExceptions)
                {
                    stack.Push(inner);
                }
            }
        }

        return string.Join(" -> ", names);
    }

    private static void WriteWorkerResult(string path, WorkerResult result)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return;
        }

        string tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        File.WriteAllText(tmp, JsonConvert.SerializeObject(result, Formatting.None));
        if (File.Exists(path))
        {
            File.Delete(path);
        }

        File.Move(tmp, path);
    }

    private static ICommunicationBackend<T>? CreateWorkerBackend<T>(WorkerSpec spec)
    {
        if (spec.BackendKind == "SingleProcess" || spec.WorldSize <= 1)
        {
            return null;
        }

        if (spec.BackendKind == "GlooTcp")
        {
            return new GlooCommunicationBackend<T>(spec.Rank, spec.WorldSize) { MasterAddress = "127.0.0.1", MasterPort = spec.MasterPort };
        }

        return new SharedMemoryCommunicationBackend<T>(
            spec.Rank,
            spec.WorldSize,
            spec.SessionName,
            slotCapacityBytes: 32L * 1024L * 1024L,
            timeoutMilliseconds: 30_000);
    }

    private static GpuAccelerationConfig BuildGpuConfig(bool useGpu, GpuDeviceType deviceType)
    {
        if (!useGpu)
        {
            return new GpuAccelerationConfig
            {
                DeviceType = GpuDeviceType.CPU,
                UsageLevel = GpuUsageLevel.AlwaysCpu,
            };
        }

        return new GpuAccelerationConfig
        {
            DeviceType = deviceType,
            UsageLevel = GpuUsageLevel.AlwaysGpu,
            EnableGpuPersistence = true,
        };
    }

    private static async Task RunStreamingTrainWorkerAsync(WorkerSpec spec, WorkerResult result)
    {
        const int inDim = 16;
        const int hiddenDim = 32;
        const int outDim = 8;

        var (inputs, targets) = CreateSmallDataset(spec.SampleCount, inDim, outDim, seed: 505);
        var scheduler = new WarmupStableDecayScheduler(0.015, warmupSteps: 2, decayStartStep: 5, decaySteps: 6);
        var optOpts = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.015,
            MaxIterations = 100,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = !spec.CaptureRankInvariantSteps,
            MaxGradientNorm = 0.5,
            LearningRateScheduler = scheduler,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
        };
        var optimizer = spec.CaptureRankInvariantSteps
            ? new RecordingAdam(optOpts, result.RankInvariantSteps)
            : new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, optOpts);

        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(inDim),
            new DenseLayer<float>(outputSize: hiddenDim, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: hiddenDim, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: outDim, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: inDim,
            outputSize: outDim,
            layers: layers);
        var model = new FeedForwardNeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>());
        _ = model.Predict(new Tensor<float>(new[] { 1, inDim }));

        int paramLen = model.GetParameters().Length;
        if (spec.UseScrambledInit)
        {
            var scrambled = new float[paramLen];
            for (int i = 0; i < paramLen; i++)
            {
                scrambled[i] = 0.37f * (spec.Rank + 1);
            }

            model.SetParameters(new Vector<float>(scrambled));
        }
        else
        {
            var rng = RandomHelper.CreateSeededRandom(spec.InitWeightSeed);
            var w = new float[paramLen];
            for (int i = 0; i < paramLen; i++)
            {
                w[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
            }

            model.SetParameters(new Vector<float>(w));
        }

        result.InitialMse = EvaluateDatasetMse(model, inputs, targets);
        // Capturing optimizer inputs requires the reference update path. The existing compiled-update
        // and throughput tests keep their original routing and carry no capture overhead.
        if (spec.CaptureRankInvariantSteps) model.FusedSession.IsDisabled = true;

        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: spec.SampleCount,
            sampleReader: async (idx, ct) =>
            {
                if (spec.SampleDelayMs > 0)
                {
                    await Task.Delay(spec.SampleDelayMs, ct).ConfigureAwait(false);
                }

                await HoldAfterFirstCheckpointAsync(spec, ct).ConfigureAwait(false);
                return (inputs[idx], targets[idx]);
            },
            batchSize: spec.LocalBatchSize,
            prefetchCount: 1,
            numWorkers: 1);

        var backend = CreateWorkerBackend<float>(spec);
        try
        {
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = spec.DataSeed,
                    MaxSteps = spec.MaxSteps,
                    ResumeFromLatestCheckpoint = spec.ResumeFromCheckpoint,
                    DataParallelUpdateInCompiledPlan = spec.CompiledUpdate,
                    RankInvariantGradients = spec.RankInvariantGradients,
                })
                .ConfigureGpuAcceleration(BuildGpuConfig(spec.UseGpu, spec.DeviceType));

            if (spec.MixedPrecision) builder.ConfigureMixedPrecision();

            if (!string.IsNullOrWhiteSpace(spec.CheckpointDir))
            {
                var ckpt = new CheckpointManager<float, Tensor<float>, Tensor<float>>(spec.CheckpointDir);
                ckpt.ConfigureAutoCheckpointing(
                    saveFrequency: spec.SaveFrequency,
                    keepLast: 5,
                    saveOnImprovement: false);
                builder.ConfigureCheckpointManager(ckpt);
            }

            if (backend is not null)
            {
                var strategy = (DistributedStrategy)Enum.Parse(typeof(DistributedStrategy), spec.Strategy, ignoreCase: true);
                var shardingCfg = new ShardingConfiguration<float>(backend)
                {
                    OverlapCommunication = spec.OverlapCommunication,
                    GradientBucketSizeBytes = spec.GradientBucketSizeBytes,
                };
                builder.ConfigureDistributedTraining(backend, strategy, shardingCfg);
            }

            using var trained = await builder.BuildAsync().ConfigureAwait(false);

            // BuildAsync restores the worker's caller engine. Read the training diagnostics
            // and evaluate the final model on the engine that this result retained.
            using var trainingEngine = trained.EnterModelEngine(training: true);

            result.EngineName = AiDotNetEngine.Current.Name;
            result.DeterministicMode = AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode;
            result.SupportsGpu = AiDotNetEngine.Current.SupportsGpu;
            result.FinalWeights = model.GetParameters().ToArray();
            result.FinalMse = EvaluateDatasetMse(model, inputs, targets);
            result.FinalLearningRate = optimizer.GetCurrentLearningRate();
            var (updateSteps, exchanges, updateLaunches, split) = AiDotNet.Training.CompiledTapeTrainingStep<float>.DistributedCompiledUpdateDiagnostics;
            result.CompiledUpdateSteps = updateSteps;
            if (AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlanIdentity is AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanLossScaling scaledPlan
                && scaledPlan.ReadLossScaleState() is { } scaleState)
            {
                result.LossScale = scaleState.Scale;
                result.OverflowSteps = scaleState.OverflowSteps;
            }
            result.FusedMissReason = "route: " + model.LastTrainingRoute + " | gate: " + model.LastFusedGateMissReason + " | session: " + model.FusedSession.LastMissReason;
            result.GradientExchanges = exchanges;
            result.UpdateGraphLaunches = updateLaunches;
            result.SplitStepGraph = split;
        }
        finally
        {
            if (backend is not null)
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
    }

    private static FileStream? OpenBenchmarkFixture(string name)
    {
        string? directory = Environment.GetEnvironmentVariable("AIDOTNET_DIST_BENCH_FIXTURES");
        if (string.IsNullOrWhiteSpace(directory)) return null;
        Directory.CreateDirectory(directory);
        return File.Create(Path.Combine(directory, name));
    }

    private static T[] Widen<T>(float[] values) =>
        typeof(T) == typeof(double) ? (T[])(object)Array.ConvertAll(values, v => (double)v) : (T[])(object)values;

    private static void RunFourLayerMlpBenchmarkWorker<T>(WorkerSpec spec, WorkerResult result)
    {
        // Exact same 4-layer architecture as bench_pytorch_ddp_gloo.py:
        // 1024 -> 2048 (ReLU) -> 2048 (ReLU) -> 2048 (ReLU) -> 1024 (Identity) = 12,590,080 FP32 params (50.36 MB)
        const int inputDim = 1024;
        const int hiddenDim = 2048;
        const int outputDim = 1024;

        if (spec.UseGpu)
        {
            bool gpuReady = AiDotNetEngine.AutoDetectAndConfigureGpu();
            if (!gpuReady || !AiDotNetEngine.Current.SupportsGpu)
            {
                throw new InvalidOperationException("GPU engine failed to initialize in benchmark worker.");
            }
        }

        result.EngineName = AiDotNetEngine.Current.Name;
        result.SupportsGpu = AiDotNetEngine.Current.SupportsGpu;

        var backend = CreateWorkerBackend<T>(spec)
            ?? throw new InvalidOperationException("Distributed benchmark worker requires a communication backend.");
        backend.Initialize();

        try
        {
            int totalIters = spec.WarmupSteps + spec.TimedSteps;
            int localBs = spec.LocalBatchSize;
            int globalBs = spec.GlobalBatchSizeForBenchmark;

            foreach (int seed in spec.BenchmarkSeeds)
            {
                var optOpts = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = 1e-3,
                    MaxIterations = 1000,
                    UseAdaptiveLearningRate = false,
                    UseEarlyStopping = false,
                    Tolerance = 0.0,
                    EnableGradientClipping = false,
                    FitnessCalculator = new MeanSquaredErrorFitnessCalculator<T, Tensor<T>, Tensor<T>>(),
                };
                var optimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, optOpts);

                var layers = new List<ILayer<T>>
                {
                    new InputLayer<T>(inputDim),
                    new DenseLayer<T>(outputSize: hiddenDim, activationFunction: new ReLUActivation<T>()),
                    new DenseLayer<T>(outputSize: hiddenDim, activationFunction: new ReLUActivation<T>()),
                    new DenseLayer<T>(outputSize: hiddenDim, activationFunction: new ReLUActivation<T>()),
                    new DenseLayer<T>(outputSize: outputDim, activationFunction: new IdentityActivation<T>()),
                };
                var arch = new NeuralNetworkArchitecture<T>(
                    inputType: InputType.OneDimensional,
                    taskType: NeuralNetworkTaskType.Regression,
                    inputSize: inputDim,
                    outputSize: outputDim,
                    layers: layers);
                var model = new FeedForwardNeuralNetwork<T>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<T>());
                _ = model.Predict(new Tensor<T>(new[] { 1, inputDim }));

                var initRng = RandomHelper.CreateSeededRandom(seed);
                int paramCount = model.GetParameters().Length;
                var initArr = new float[paramCount];
                float scale = (float)Math.Sqrt(2.0 / inputDim);
                for (int i = 0; i < paramCount; i++)
                {
                    initArr[i] = (float)(initRng.NextDouble() * 2.0 - 1.0) * scale;
                }

                if (spec.Rank == 0 && !spec.Float64)
                {
                    using var weights = OpenBenchmarkFixture($"weights-{seed}.f32");
                    weights?.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(initArr.AsSpan()));
                }

                model.SetParameters(new Vector<T>(Widen<T>(initArr)));
                model.SetBaseTrainOptimizer(optimizer);
                model.FusedSession.IsDisabled = spec.DisableFusedSession; // Set after Predict/SetParameters so InvalidateParameterCountCache cannot reset it

                var shardingCfg = new ShardingConfiguration<T>(backend)
                {
                    OverlapCommunication = spec.OverlapCommunication,
                    GradientBucketSizeBytes = spec.GradientBucketSizeBytes,
                };
                using var coordinator = new DistributedTapeCoordinator<T>(backend, DistributedStrategy.DDP, shardingCfg);
                model.DistributedCoordinator = coordinator;

                var trainableParams = model.Layers.OfType<ITrainableLayer<T>>().SelectMany(l => l.GetTrainableParameters()).ToList();
                coordinator.EnsureInitialParametersSynchronized(
                    trainableParams,
                    () => (AiDotNetEngine.Current as DirectGpuTensorEngine)?.InvalidateAllWeightCaches());

                // Pre-generate deterministic input/target batches outside timed region (zero target leakage)
                var dataRng = RandomHelper.CreateSeededRandom(seed * 1000 + spec.Rank * 97 + 17);
                var xBatches = new Tensor<T>[totalIters];
                var yBatches = new Tensor<T>[totalIters];
                using var inputs = spec.Float64 ? null : OpenBenchmarkFixture($"batches-{seed}-{spec.Rank}-{localBs}.f32");
                for (int s = 0; s < totalIters; s++)
                {
                    var xArr = new float[localBs * inputDim];
                    var yArr = new float[localBs * outputDim];
                    for (int i = 0; i < xArr.Length; i++)
                    {
                        xArr[i] = (float)(dataRng.NextDouble() * 2.0 - 1.0);
                    }

                    for (int i = 0; i < yArr.Length; i++)
                    {
                        yArr[i] = (float)(dataRng.NextDouble() * 2.0 - 1.0);
                    }

                    inputs?.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(xArr.AsSpan()));
                    inputs?.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(yArr.AsSpan()));
                    xBatches[s] = new Tensor<T>(new[] { localBs, inputDim }, new Vector<T>(Widen<T>(xArr)));
                    yBatches[s] = new Tensor<T>(new[] { localBs, outputDim }, new Vector<T>(Widen<T>(yArr)));
                }

                inputs?.Flush();

                var stepMs = new double[spec.TimedSteps];
                var commMs = new double[spec.TimedSteps];
                var exposedMs = new double[spec.TimedSteps];
                var commShare = new double[spec.TimedSteps];
                var tput = new double[spec.TimedSteps];
                double firstLoss = 0.0;
                double lastLoss = 0.0;
                var losses = new double[totalIters];

                var asyncBackend = backend as IAsyncCommunicationBackend<T>;
                backend.Barrier();

                for (int stepIdx = 0; stepIdx < totalIters; stepIdx++)
                {
                    backend.Barrier();
                    double commBefore = asyncBackend?.TotalCollectiveMilliseconds ?? 0.0;

                    long t0 = Stopwatch.GetTimestamp();
                    model.Train(xBatches[stepIdx], yBatches[stepIdx]);
                    (AiDotNetEngine.Current as DirectGpuTensorEngine)?.GetBackend()?.Synchronize();

                    long t1 = Stopwatch.GetTimestamp();

                    double rawStepMs = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
                    double rawCommMs = coordinator.LastStepCommunicationMilliseconds > 0.0
                        ? coordinator.LastStepCommunicationMilliseconds
                        : Math.Max(0.0, (asyncBackend?.TotalCollectiveMilliseconds ?? 0.0) - commBefore);
                    double rawExposedMs = coordinator.LastStepExposedCommunicationMilliseconds;
                    double share = rawStepMs > 0.0 ? rawCommMs / rawStepMs : double.NaN;
                    double samplesPerSec = rawStepMs > 0.0 ? globalBs / (rawStepMs / 1000.0) : double.NaN;
                    losses[stepIdx] = Convert.ToDouble(model.GetLastLoss());

                    if (stepIdx >= spec.WarmupSteps)
                    {
                        int recIdx = stepIdx - spec.WarmupSteps;
                        stepMs[recIdx] = rawStepMs;
                        commMs[recIdx] = rawCommMs;
                        exposedMs[recIdx] = rawExposedMs;
                        commShare[recIdx] = share;
                        tput[recIdx] = samplesPerSec;
                        double lossVal = losses[stepIdx];
                        if (recIdx == 0)
                        {
                            firstLoss = lossVal;
                        }

                        lastLoss = lossVal;
                    }
                }

                model.DistributedCoordinator = null;

                result.BenchmarkRecords.Add(new BenchmarkSeedRecord
                {
                    Seed = seed,
                    Rank = spec.Rank,
                    LocalBatchSize = localBs,
                    GlobalBatchSize = globalBs,
                    ParamCount = paramCount,
                    StepMs = stepMs,
                    CommMs = commMs,
                    ExposedCommMs = exposedMs,
                    CommShare = commShare,
                    ThroughputSamplesPerSec = tput,
                    FirstLoss = firstLoss,
                    LastLoss = lastLoss,
                    Losses = losses,
                });
            }
        }
        finally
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
    }

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) CreateSmallDataset(
        int count,
        int inDim,
        int outDim,
        int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var inputs = new Tensor<float>[count];
        var targets = new Tensor<float>[count];
        for (int i = 0; i < count; i++)
        {
            var x = new float[inDim];
            for (int d = 0; d < inDim; d++)
            {
                x[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }

            var y = new float[outDim];
            for (int o = 0; o < outDim; o++)
            {
                float sum = 0.05f * (o + 1);
                for (int d = 0; d < inDim; d++)
                {
                    sum += (((d + o) & 1) == 0 ? 0.5f : -0.35f) * x[d];
                }

                y[o] = sum;
            }

            inputs[i] = new Tensor<float>(new[] { inDim }, new Vector<float>(x));
            targets[i] = new Tensor<float>(new[] { outDim }, new Vector<float>(y));
        }

        return (inputs, targets);
    }

    private static double EvaluateDatasetMse(FeedForwardNeuralNetwork<float> model, Tensor<float>[] inputs, Tensor<float>[] targets)
    {
        int n = inputs.Length;
        int inW = inputs[0].Length;
        int outW = targets[0].Length;
        var flatX = new float[n * inW];
        var flatY = new float[n * outW];
        for (int i = 0; i < n; i++)
        {
            inputs[i].Data.Span.CopyTo(flatX.AsSpan(i * inW, inW));
            targets[i].Data.Span.CopyTo(flatY.AsSpan(i * outW, outW));
        }

        var pred = model.Predict(new Tensor<float>(new[] { n, inW }, new Vector<float>(flatX)));
        var pSpan = pred.AsSpan();
        double sum = 0.0;
        for (int i = 0; i < pSpan.Length; i++)
        {
            double d = (double)pSpan[i] - flatY[i];
            sum += d * d;
        }

        return sum / pSpan.Length;
    }

    #endregion

    #region Dynamic Child Host Compilation & Process Orchestration

    private static readonly Lazy<string> WorkerHostDllPath = new Lazy<string>(BuildWorkerHostExecutable, isThreadSafe: true);
    private static readonly Lazy<IReadOnlyList<string>> DetectedNvidiaGpus = new Lazy<IReadOnlyList<string>>(QueryNvidiaSmiGpus, isThreadSafe: true);

    private static string BuildWorkerHostExecutable()
    {
        string hostDir = Path.Combine(Path.GetTempPath(), "aidotnet-dist-worker-host-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(hostDir);

        const string hostSource = @"
using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Threading.Tasks;

public static class Program
{
    public static async Task<int> Main(string[] args)
    {
        string baseDir = args[0];
        string specPath = args[1];
        string testDll = Path.Combine(baseDir, ""AiDotNetTests.dll"");
        var resolver = new AssemblyDependencyResolver(testDll);

        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            string? resolved = resolver.ResolveAssemblyToPath(name);
            if (resolved != null && File.Exists(resolved))
            {
                return ctx.LoadFromAssemblyPath(resolved);
            }
            string local = Path.Combine(baseDir, name.Name + "".dll"");
            return File.Exists(local) ? ctx.LoadFromAssemblyPath(local) : null;
        };

        AssemblyLoadContext.Default.ResolvingUnmanagedDll += (asm, unmanagedName) =>
        {
            string? resolved = resolver.ResolveUnmanagedDllToPath(unmanagedName);
            if (resolved != null && File.Exists(resolved))
            {
                return NativeLibrary.Load(resolved);
            }
            return IntPtr.Zero;
        };

        return await InvokeWorkerAsync(specPath).ConfigureAwait(false);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Task<int> InvokeWorkerAsync(string specPath)
        => AiDotNet.Tests.IntegrationTests.DistributedTraining.MultiProcessGpuDistributedAcceptanceTests.RunChildWorkerFromSpecAsync(specPath);
}";

        string tpa = (string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")
            ?? throw new InvalidOperationException("TRUSTED_PLATFORM_ASSEMBLIES is unavailable.");
        var seenPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var references = new List<MetadataReference>();
        foreach (string asmPath in tpa.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            if (File.Exists(asmPath) && seenPaths.Add(asmPath))
            {
                references.Add(MetadataReference.CreateFromFile(asmPath));
            }
        }

        string testAssemblyPath = typeof(MultiProcessGpuDistributedAcceptanceTests).Assembly.Location;
        if (!string.IsNullOrWhiteSpace(testAssemblyPath) && File.Exists(testAssemblyPath) && seenPaths.Add(testAssemblyPath))
        {
            references.Add(MetadataReference.CreateFromFile(testAssemblyPath));
        }

        var tree = CSharpSyntaxTree.ParseText(hostSource);
        var compilation = CSharpCompilation.Create(
            assemblyName: "DistRankWorkerHost",
            syntaxTrees: new[] { tree },
            references: references,
            options: new CSharpCompilationOptions(OutputKind.ConsoleApplication));

        string dllPath = Path.Combine(hostDir, "DistRankWorkerHost.dll");
        var emitResult = compilation.Emit(dllPath);
        if (!emitResult.Success)
        {
            string errors = string.Join(Environment.NewLine, emitResult.Diagnostics.Select(d => d.ToString()));
            throw new InvalidOperationException($"Failed to compile DistRankWorkerHost:{Environment.NewLine}{errors}");
        }

        string sourceRuntimeConfig = Path.Combine(AppContext.BaseDirectory, "AiDotNetTests.runtimeconfig.json");
        string targetRuntimeConfig = Path.Combine(hostDir, "DistRankWorkerHost.runtimeconfig.json");
        File.Copy(sourceRuntimeConfig, targetRuntimeConfig, overwrite: true);

        return dllPath;
    }

    private static IReadOnlyList<string> QueryNvidiaSmiGpus()
    {
        try
        {
            var psi = new ProcessStartInfo("nvidia-smi")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            psi.ArgumentList.Add("--query-gpu=name");
            psi.ArgumentList.Add("--format=csv,noheader");
            using var proc = Process.Start(psi);
            if (proc is null)
            {
                return Array.Empty<string>();
            }

            Task<string> stdoutTask = proc.StandardOutput.ReadToEndAsync();
            Task<string> stderrTask = proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(5000))
            {
                try
                {
                    proc.Kill(entireProcessTree: true);
                }
                catch (Exception)
                {
                }

                return Array.Empty<string>();
            }

            Task.WaitAll(new Task[] { stdoutTask, stderrTask }, 2000);
            if (proc.ExitCode != 0 || stdoutTask.Status != TaskStatus.RanToCompletion)
            {
                return Array.Empty<string>();
            }

            return stdoutTask.Result
                .Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)
                .Select(s => s.Trim())
                .Where(s => s.Length > 0)
                .ToArray();
        }
        catch (Exception)
        {
            return Array.Empty<string>();
        }
    }

    private static bool HasCompletedCheckpoint(string? checkpointDir)
    {
        return !string.IsNullOrWhiteSpace(checkpointDir)
            && Directory.Exists(checkpointDir)
            && Directory.GetFiles(checkpointDir, "*.json").Any(f => f.IndexOf(".tmp", StringComparison.OrdinalIgnoreCase) < 0);
    }

    /// <summary>Runs inside the worker: parks the sample reader once the first checkpoint exists (see the spec).</summary>
    private static async Task HoldAfterFirstCheckpointAsync(WorkerSpec spec, CancellationToken cancellationToken)
    {
        string? marker = spec.HoldAfterFirstCheckpointMarker;
        if (string.IsNullOrWhiteSpace(marker) || !HasCompletedCheckpoint(spec.CheckpointDir))
        {
            return;
        }

        string release = marker + ".release";
        if (File.Exists(release))
        {
            return;
        }

        File.WriteAllText(marker + ".rank" + spec.Rank.ToString(CultureInfo.InvariantCulture), "holding");
        long start = Stopwatch.GetTimestamp();
        while (!File.Exists(release))
        {
            double waited = (Stopwatch.GetTimestamp() - start) / (double)Stopwatch.Frequency;
            if (waited > 180.0)
            {
                throw new TimeoutException("The worker was held after its first checkpoint and never released.");
            }

            await Task.Delay(20, cancellationToken).ConfigureAwait(false);
        }
    }

    private sealed class RunningWorker : IDisposable
    {
        public RunningWorker(Process process, string specPath, string resultPath, Task<string> stdoutTask, Task<string> stderrTask)
        {
            Process = process;
            SpecPath = specPath;
            ResultPath = resultPath;
            StdoutTask = stdoutTask;
            StderrTask = stderrTask;
        }

        public Process Process { get; }
        public string SpecPath { get; }
        public string ResultPath { get; }
        public Task<string> StdoutTask { get; }
        public Task<string> StderrTask { get; }

        /// <summary>Called with the process when the worker is disposed, before the process handle is released.</summary>
        public Action<Process>? Disposing { get; set; }

        public void Dispose()
        {
            Disposing?.Invoke(Process);
            try
            {
                if (!Process.HasExited)
                {
                    Process.Kill(entireProcessTree: true);
                }
            }
            catch (Exception)
            {
            }

            Process.Dispose();
        }
    }

    private RunningWorker StartWorkerProcess(WorkerSpec spec)
    {
        string id = Guid.NewGuid().ToString("N");
        string specPath = Path.Combine(_workerEvidenceDirectory, $"worker_spec_r{spec.Rank}_{id}.json");
        string resultPath = Path.Combine(_workerEvidenceDirectory, $"worker_result_r{spec.Rank}_{id}.json");
        spec.ResultPath = resultPath;
        File.WriteAllText(specPath, JsonConvert.SerializeObject(spec));

        string hostDll = WorkerHostDllPath.Value;
        var psi = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            WorkingDirectory = AppContext.BaseDirectory,
        };
        psi.ArgumentList.Add(hostDll);
        psi.ArgumentList.Add(AppContext.BaseDirectory);
        psi.ArgumentList.Add(specPath);

        psi.Environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID";
        if (spec.UseGpu)
        {
            psi.Environment["CUDA_VISIBLE_DEVICES"] = spec.CudaVisibleDevicesOverride
                ?? spec.PhysicalGpuIndex.ToString(CultureInfo.InvariantCulture);
            psi.Environment.Remove("AIDOTNET_DISABLE_GPU");
        }
        else
        {
            psi.Environment["AIDOTNET_DISABLE_GPU"] = "1";
        }

        var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start child dotnet worker process.");
        var stdoutTask = proc.StandardOutput.ReadToEndAsync();
        var stderrTask = proc.StandardError.ReadToEndAsync();
        lock (_startedWorkersLock)
        {
            _startedWorkers.Add(proc);
        }

        return new RunningWorker(proc, specPath, resultPath, stdoutTask, stderrTask)
        {
            Disposing = disposed =>
            {
                lock (_startedWorkersLock)
                {
                    _startedWorkers.Remove(disposed);
                }
            },
        };
    }

    private static async Task<(int ExitCode, WorkerResult? Result, string Stdout, string Stderr)> WaitForWorkerAsync(
        RunningWorker worker,
        TimeSpan timeout)
    {
        using var cts = new CancellationTokenSource(timeout);
        try
        {
            await worker.Process.WaitForExitAsync(cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            try
            {
                worker.Process.Kill(entireProcessTree: true);
            }
            catch (Exception)
            {
            }

            throw new TimeoutException($"Child worker PID {worker.Process.Id} timed out after {timeout.TotalSeconds:F1}s.");
        }

        string stdout = await worker.StdoutTask.ConfigureAwait(false);
        string stderr = await worker.StderrTask.ConfigureAwait(false);
        WorkerResult? res = null;
        if (File.Exists(worker.ResultPath))
        {
            res = JsonConvert.DeserializeObject<WorkerResult>(File.ReadAllText(worker.ResultPath));
        }

        return (worker.Process.ExitCode, res, stdout, stderr);
    }

    private static WorkerResult RequireSucceededResult(
        (int ExitCode, WorkerResult? Result, string Stdout, string Stderr) outcome,
        string context)
    {
        Assert.True(outcome.ExitCode == 0 && outcome.Result is { Succeeded: true },
            $"{context} failed (exit={outcome.ExitCode}): {outcome.Result?.ExceptionMessage ?? outcome.Stderr}");
        return outcome.Result ?? throw new InvalidOperationException($"{context} returned null WorkerResult.");
    }

    private static async Task<((int ExitCode, WorkerResult? Result, string Stdout, string Stderr) Rank0, (int ExitCode, WorkerResult? Result, string Stdout, string Stderr) Rank1)>
        WaitForWorkerPairAsync(RunningWorker worker0, RunningWorker worker1, TimeSpan timeout)
    {
        var t0 = WaitForWorkerAsync(worker0, timeout);
        var t1 = WaitForWorkerAsync(worker1, timeout);

        var firstDone = await Task.WhenAny(t0, t1).ConfigureAwait(false);
        var firstRes = await firstDone.ConfigureAwait(false);
        if (firstRes.ExitCode != 0 || firstRes.Result is not { Succeeded: true })
        {
            var otherTask = ReferenceEquals(firstDone, t0) ? t1 : t0;
            var otherWorker = ReferenceEquals(firstDone, t0) ? worker1 : worker0;
            var grace = await Task.WhenAny(otherTask, Task.Delay(TimeSpan.FromSeconds(3))).ConfigureAwait(false);
            if (!ReferenceEquals(grace, otherTask))
            {
                try
                {
                    otherWorker.Process.Kill(entireProcessTree: true);
                }
                catch (Exception)
                {
                }
            }
        }

        var both = await Task.WhenAll(t0, t1).ConfigureAwait(false);
        return (both[0], both[1]);
    }

    private static int s_portProbeCounter = Environment.TickCount & 0x3FFF;

    private static int FindFreePortPair()
    {
        // Stay strictly below Windows' dynamic ephemeral port pool (49152..65535) and probe IPAddress.Any
        // to match GlooCommunicationBackend's listener bind address.
        for (int attempt = 0; attempt < 60; attempt++)
        {
            int step = Interlocked.Increment(ref s_portProbeCounter);
            int basePort = 22000 + ((step * 37) % 10000) * 2;
            TcpListener? l0 = null;
            TcpListener? l1 = null;
            try
            {
                l0 = new TcpListener(IPAddress.Any, basePort);
                l0.Start();
                l1 = new TcpListener(IPAddress.Any, basePort + 1);
                l1.Start();
                l1.Stop();
                l0.Stop();
                return basePort;
            }
            catch (SocketException)
            {
                try { l1?.Stop(); } catch { }
                try { l0?.Stop(); } catch { }
            }
        }

        throw new IOException("Could not allocate two consecutive free TCP ports in 22000..42000.");
    }

    private static double MaxAbsDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.False(float.IsNaN(a[i]) || float.IsInfinity(a[i]), $"Non-finite value at index {i} of first array: {a[i]}");
            Assert.False(float.IsNaN(b[i]) || float.IsInfinity(b[i]), $"Non-finite value at index {i} of second array: {b[i]}");
            double d = Math.Abs((double)a[i] - b[i]);
            if (d > max)
            {
                max = d;
            }
        }

        return max;
    }

    private static (double Median, double Iqr, double P95, double Mean, double Sd) Summarize(IReadOnlyList<double> values)
    {
        var sorted = values.OrderBy(x => x).ToArray();
        int n = sorted.Length;
        if (n == 0)
        {
            return (double.NaN, double.NaN, double.NaN, double.NaN, double.NaN);
        }

        double Percentile(double p)
        {
            double idx = (n - 1) * p;
            int lo = (int)Math.Floor(idx);
            int hi = (int)Math.Ceiling(idx);
            return lo == hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
        }

        double p25 = Percentile(0.25);
        double med = Percentile(0.50);
        double p75 = Percentile(0.75);
        double p95 = Percentile(0.95);
        double mean = sorted.Average();
        double sd = 0.0;
        if (n > 1)
        {
            double sumSq = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = sorted[i] - mean;
                sumSq += d * d;
            }

            sd = Math.Sqrt(sumSq / (n - 1));
        }

        return (med, p75 - p25, p95, mean, sd);
    }

    #endregion

    #region (a) 2-Process Trajectory Parity (Deterministic CPU + 2-GPU RTX 3080 & RTX 3090)

    [SkippableFact(Timeout = 240000)]
    public async Task TwoProcess_CpuDeterministicAndTwoGpuStreaming_ReproducesSingleProcessRun()
    {
        var gpus = DetectedNvidiaGpus.Value;
        Skip.If(gpus.Count < 2, $"Requires >=2 NVIDIA GPUs; found {gpus.Count}.");
        _output.WriteLine($"Detected GPUs (PCI_BUS_ID): GPU 0 = {gpus[0]}, GPU 1 = {gpus[1]}");

        // Part 1: Deterministic CPU/FMA-matched 2-process vs 1-process parity
        using (var singleCpu = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SingleProcess",
            Rank = 0,
            WorldSize = 1,
            UseGpu = false,
            SampleCount = 32,
            LocalBatchSize = 16,
            MaxSteps = 8,
            DataSeed = 2026,
            InitWeightSeed = 88,
        }))
        {
            var res1 = RequireSucceededResult(await WaitForWorkerAsync(singleCpu, TimeSpan.FromSeconds(60)), "1-process CPU");

            string cpuShm = "mp_cpu_" + Guid.NewGuid().ToString("N");
            using var r0Cpu = StartWorkerProcess(new WorkerSpec
            {
                Mode = "StreamingTrain",
                BackendKind = "SharedMemory",
                Rank = 0,
                WorldSize = 2,
                SessionName = cpuShm,
                UseGpu = false,
                SampleCount = 32,
                LocalBatchSize = 8,
                MaxSteps = 8,
                DataSeed = 2026,
                InitWeightSeed = 88,
            });
            using var r1Cpu = StartWorkerProcess(new WorkerSpec
            {
                Mode = "StreamingTrain",
                BackendKind = "SharedMemory",
                Rank = 1,
                WorldSize = 2,
                SessionName = cpuShm,
                UseGpu = false,
                SampleCount = 32,
                LocalBatchSize = 8,
                MaxSteps = 8,
                DataSeed = 2026,
                InitWeightSeed = 88,
            });

            var (cpu0, cpu1) = await WaitForWorkerPairAsync(r0Cpu, r1Cpu, TimeSpan.FromSeconds(60));
            var cpuRes0 = RequireSucceededResult(cpu0, "Rank 0 CPU");
            var cpuRes1 = RequireSucceededResult(cpu1, "Rank 1 CPU");

            // Canonical ordered reduction across shared memory yields bit-identical post-step weights across ranks!
            Assert.Equal(0.0, MaxAbsDiff(cpuRes0.FinalWeights, cpuRes1.FinalWeights), 9);
            Assert.True(MaxAbsDiff(res1.FinalWeights, cpuRes0.FinalWeights) < 1e-5,
                $"2-process CPU diverged from 1-process CPU by {MaxAbsDiff(res1.FinalWeights, cpuRes0.FinalWeights)}.");
        }

        // Part 2: 2-Process 2-GPU (GPU 0 = RTX 3080, GPU 1 = RTX 3090) across 3 seeds vs 1-Process GPU
        int[] seeds = { 101, 202, 303 };
        var singleGpuMses = new List<double>();
        var twoGpuMses = new List<double>();

        // Acceptance across the two card models (measured 2026-11-25, deterministic mode): the same run is bit-identical
        // on the same card, but the RTX 3080 and RTX 3090 differ. A per-op probe with identical inputs on each card
        // (raw float32 outputs, two reruns per card) found every elementwise, softmax, layer-norm and most GEMM
        // outputs bit-identical across the cards, and one GEMM shape (512x128x384) different in 171,719 of 196,608
        // elements (max 2.15e-6): the GEMM algorithm is chosen per device (the cards differ in SM count), so the summation order
        // differs. Bit-identity across card models is therefore not the contract. The 2-GPU run must instead stay
        // within the cross-device spread this test measures: the same 1-process run on each card.
        foreach (int seed in seeds)
        {
            WorkerResult otherCardRes;
            using (var otherCard = StartWorkerProcess(new WorkerSpec
            {
                Mode = "StreamingTrain",
                BackendKind = "SingleProcess",
                Rank = 0,
                WorldSize = 1,
                UseGpu = true,
                PhysicalGpuIndex = 1,
                SampleCount = 32,
                LocalBatchSize = 16,
                MaxSteps = 8,
                DataSeed = seed,
                InitWeightSeed = seed + 50,
            }))
            {
                otherCardRes = RequireSucceededResult(
                    await WaitForWorkerAsync(otherCard, TimeSpan.FromSeconds(90)),
                    $"1-process GPU 1 seed {seed}");
            }

            WorkerResult singleGpuRes;
            using (var singleGpu = StartWorkerProcess(new WorkerSpec
            {
                Mode = "StreamingTrain",
                BackendKind = "SingleProcess",
                Rank = 0,
                WorldSize = 1,
                UseGpu = true,
                PhysicalGpuIndex = 0,
                SampleCount = 32,
                LocalBatchSize = 16,
                MaxSteps = 8,
                DataSeed = seed,
                InitWeightSeed = seed + 50,
            }))
            {
                singleGpuRes = RequireSucceededResult(
                    await WaitForWorkerAsync(singleGpu, TimeSpan.FromSeconds(90)),
                    $"1-process GPU seed {seed}");
                Assert.True(singleGpuRes.SupportsGpu, $"Expected GPU engine in 1-process worker, got {singleGpuRes.EngineName}.");
            }

            string gpuShm = $"mp_gpu_{seed}_" + Guid.NewGuid().ToString("N");
            using var r0Gpu = StartWorkerProcess(new WorkerSpec
            {
                Mode = "StreamingTrain",
                BackendKind = "SharedMemory",
                Rank = 0,
                WorldSize = 2,
                SessionName = gpuShm,
                UseGpu = true,
                PhysicalGpuIndex = 0, // RTX 3080
                SampleCount = 32,
                LocalBatchSize = 8,
                MaxSteps = 8,
                DataSeed = seed,
                InitWeightSeed = seed + 50,
            });
            using var r1Gpu = StartWorkerProcess(new WorkerSpec
            {
                Mode = "StreamingTrain",
                BackendKind = "SharedMemory",
                Rank = 1,
                WorldSize = 2,
                SessionName = gpuShm,
                UseGpu = true,
                PhysicalGpuIndex = 1, // RTX 3090
                SampleCount = 32,
                LocalBatchSize = 8,
                MaxSteps = 8,
                DataSeed = seed,
                InitWeightSeed = seed + 50,
            });

            var (gpu0, gpu1) = await WaitForWorkerPairAsync(r0Gpu, r1Gpu, TimeSpan.FromSeconds(90));
            var res0 = RequireSucceededResult(gpu0, $"Rank 0 GPU seed {seed}");
            var res1 = RequireSucceededResult(gpu1, $"Rank 1 GPU seed {seed}");
            Assert.True(res0.SupportsGpu && res1.SupportsGpu);
            Assert.Equal("0", res0.CudaVisibleDevices);
            Assert.Equal("1", res1.CudaVisibleDevices);
            Assert.NotEqual(res0.ProcessId, res1.ProcessId);

            Assert.True(res0.FinalMse < res0.InitialMse, $"2-GPU seed {seed} did not reduce MSE ({res0.InitialMse} -> {res0.FinalMse}).");
            Assert.True(MaxAbsDiff(res0.FinalWeights, res1.FinalWeights) < 1e-6,
                $"Rank 0 and Rank 1 GPU weights diverged on seed {seed}: {MaxAbsDiff(res0.FinalWeights, res1.FinalWeights)}.");
            double diffVsSingle = MaxAbsDiff(singleGpuRes.FinalWeights, res0.FinalWeights);
            double crossDevice = MaxAbsDiff(singleGpuRes.FinalWeights, otherCardRes.FinalWeights);
            _output.WriteLine($"Seed {seed}: 1-GPU FinalMSE={singleGpuRes.FinalMse:F6}, 2-GPU FinalMSE={res0.FinalMse:F6}, "
                + $"MaxWeightDiff 2-GPU vs GPU 0 = {diffVsSingle:E3}, GPU 0 vs GPU 1 (same run) = {crossDevice:E3}");
            // The 2-GPU step also runs its GEMMs at the half batch (8, not 16), a second summation-order change of the
            // same kind, hence twice the measured cross-device spread (and an FP32 floor when the cards happen to
            // agree on this seed).
            double bound = Math.Max(2.0 * crossDevice, 1e-6);
            Assert.True(diffVsSingle <= bound,
                $"2-GPU (RTX 3080 + RTX 3090) diverged from 1-GPU on seed {seed} by {diffVsSingle}, beyond twice the "
                + $"cross-device spread {crossDevice}.");

            singleGpuMses.Add(singleGpuRes.FinalMse);
            twoGpuMses.Add(res0.FinalMse);
        }

        double seedSpread = singleGpuMses.Max() - singleGpuMses.Min();
        double meanMseDiff = Math.Abs(singleGpuMses.Average() - twoGpuMses.Average());
        Assert.True(meanMseDiff <= Math.Max(1e-5, seedSpread),
            $"Mean MSE diff ({meanMseDiff:E3}) exceeded 3-seed spread ({seedSpread:E3}).");
    }

    #endregion

    #region Compiled DDP update (fused optimizer in the plan) vs the eager DDP reference and one process

    /// <summary>
    /// Two processes on one GPU (named by <c>AIDOTNET_TEST_DDP_GPU</c>, a CUDA_VISIBLE_DEVICES value) train the same
    /// streaming run three ways: one process on the full batch, DDP with the reference update (the optimizer instance
    /// steps on the reduced gradients), and DDP with the update in the compiled plan (gradient all-reduce between the
    /// backward graph and the fused-optimizer graph). All three must end at the same weights within fp32 tolerance, and
    /// the compiled run must actually have run its update in the plan as a graph.
    /// </summary>
    [SkippableFact(Timeout = 400000)]
    public async Task TwoProcessDdp_CompiledUpdate_MatchesEagerDdpAndOneProcess()
    {
        string? device = Environment.GetEnvironmentVariable("AIDOTNET_TEST_DDP_GPU");
        Skip.If(string.IsNullOrWhiteSpace(device), "AIDOTNET_TEST_DDP_GPU (a CUDA_VISIBLE_DEVICES value) is not set.");
        const int samples = 32, steps = 12, initSeed = 151, dataSeed = 2027;
        WorkerSpec Spec(string backend, int rank, int world, int batch, string session, bool compiled) => new()
        {
            Mode = "StreamingTrain", BackendKind = backend, Rank = rank, WorldSize = world, SessionName = session,
            UseGpu = true, CudaVisibleDevicesOverride = device, SampleCount = samples, LocalBatchSize = batch,
            MaxSteps = steps, DataSeed = dataSeed, InitWeightSeed = initSeed, CompiledUpdate = compiled,
        };

        WorkerResult single;
        using (var w = StartWorkerProcess(Spec("SingleProcess", 0, 1, 16, "unused", compiled: false)))
        {
            var outcome = await WaitForWorkerAsync(w, TimeSpan.FromSeconds(120));
            foreach (var line in (outcome.Stderr ?? string.Empty).Split('\n'))
                if (line.Contains("[FUSED-STEP]")) _output.WriteLine("1 process " + line.TrimEnd());
            single = RequireSucceededResult(outcome, "1 process, batch 16");
        }

        async Task<(WorkerResult R0, WorkerResult R1)> Ddp(bool compiled)
        {
            string session = "mp_cu_" + Guid.NewGuid().ToString("N");
            using var r0 = StartWorkerProcess(Spec("SharedMemory", 0, 2, 8, session, compiled));
            using var r1 = StartWorkerProcess(Spec("SharedMemory", 1, 2, 8, session, compiled));
            var (o0, o1) = await WaitForWorkerPairAsync(r0, r1, TimeSpan.FromSeconds(150));
            foreach (var line in (o0.Stderr ?? string.Empty).Split('\n'))
                if (line.Contains("[FUSED-")) _output.WriteLine($"rank 0 (compiled={compiled}) " + line.TrimEnd());
            if (compiled && o0.Result is { CompiledUpdateSteps: 0 })
                _output.WriteLine("rank 0 (compiled update never ran): fused miss = " + o0.Result.FusedMissReason
                    + Environment.NewLine + o0.Stdout + Environment.NewLine + o0.Stderr);
            return (RequireSucceededResult(o0, $"DDP rank 0 (compiled={compiled})"),
                RequireSucceededResult(o1, $"DDP rank 1 (compiled={compiled})"));
        }

        var eager = await Ddp(compiled: false);
        var fused = await Ddp(compiled: true);

        double ranksEager = MaxAbsDiff(eager.R0.FinalWeights, eager.R1.FinalWeights);
        double ranksFused = MaxAbsDiff(fused.R0.FinalWeights, fused.R1.FinalWeights);
        double fusedVsEager = MaxAbsDiff(eager.R0.FinalWeights, fused.R0.FinalWeights);
        double fusedVsSingle = MaxAbsDiff(single.FinalWeights, fused.R0.FinalWeights);
        double eagerVsSingle = MaxAbsDiff(single.FinalWeights, eager.R0.FinalWeights);
        double moved = MaxAbsDiff(single.FinalWeights, InitialWorkerWeights(single.FinalWeights.Length, initSeed));
        _output.WriteLine($"device={device} params={single.FinalWeights.Length} steps={steps}");
        _output.WriteLine($"compiled DDP: updateSteps r0={fused.R0.CompiledUpdateSteps} r1={fused.R1.CompiledUpdateSteps} "
            + $"exchanges={fused.R0.GradientExchanges} updateGraphLaunches={fused.R0.UpdateGraphLaunches} split={fused.R0.SplitStepGraph}");
        _output.WriteLine($"eager DDP: updateSteps r0={eager.R0.CompiledUpdateSteps}");
        _output.WriteLine($"max|w| diffs: rank0-rank1 eager={ranksEager:E3} compiled={ranksFused:E3}; compiled-eager={fusedVsEager:E3}; "
            + $"compiled-1proc={fusedVsSingle:E3}; eager-1proc={eagerVsSingle:E3}; training moved the weights by {moved:E3}");
        _output.WriteLine($"MSE: 1proc {single.InitialMse:F6}->{single.FinalMse:F6}, eager DDP ->{eager.R0.FinalMse:F6}, compiled DDP ->{fused.R0.FinalMse:F6}");

        Assert.Equal(0, eager.R0.CompiledUpdateSteps);
        Assert.True(fused.R0.CompiledUpdateSteps > 0 && fused.R0.CompiledUpdateSteps == fused.R1.CompiledUpdateSteps,
            $"the compiled update ran {fused.R0.CompiledUpdateSteps} / {fused.R1.CompiledUpdateSteps} steps on the ranks");
        Assert.True(fused.R0.SplitStepGraph, "the compiled DDP step did not run as a backward graph and an update graph");
        Assert.True(fused.R0.UpdateGraphLaunches > 0, "the update graph never launched");
        Assert.True(moved > 1e-2, "training must move the weights");
        Assert.True(ranksFused < 1e-6, $"compiled DDP ranks diverged by {ranksFused}");
        Assert.True(fusedVsEager < 1e-4, $"compiled DDP diverged from eager DDP by {fusedVsEager}");
        Assert.True(fusedVsSingle < 1e-4, $"compiled DDP diverged from one process by {fusedVsSingle}");
    }

    /// <summary>
    /// The compiled data-parallel update needs every rank to have a batch. A tail step that leaves one rank empty (9
    /// samples over a global batch of 8: the tail's one sample goes to rank 0) fails on both ranks with the same error,
    /// agreed before either enters the plan's gradient exchange, instead of one rank throwing alone while the other
    /// waits in the all-reduce until the collective timeout.
    /// </summary>
    [SkippableFact(Timeout = 400000)]
    public async Task TwoProcessDdp_CompiledUpdate_TailStepWithAnEmptyRank_FailsOnBothRanks()
    {
        string? device = Environment.GetEnvironmentVariable("AIDOTNET_TEST_DDP_GPU");
        Skip.If(string.IsNullOrWhiteSpace(device), "AIDOTNET_TEST_DDP_GPU (a CUDA_VISIBLE_DEVICES value) is not set.");
        string session = "mp_tail_" + Guid.NewGuid().ToString("N");
        WorkerSpec Spec(int rank) => new()
        {
            Mode = "StreamingTrain", BackendKind = "SharedMemory", Rank = rank, WorldSize = 2, SessionName = session,
            UseGpu = true, CudaVisibleDevicesOverride = device, SampleCount = 9, LocalBatchSize = 4, MaxSteps = 4,
            DataSeed = 2027, InitWeightSeed = 151, CompiledUpdate = true,
        };
        using var r0 = StartWorkerProcess(Spec(0));
        using var r1 = StartWorkerProcess(Spec(1));
        var (o0, o1) = await WaitForWorkerPairAsync(r0, r1, TimeSpan.FromSeconds(150));
        foreach (var (outcome, rank) in new[] { (o0, 0), (o1, 1) })
        {
            Assert.True(outcome.Result is { Succeeded: false },
                $"rank {rank}: expected the tail step to be refused (exit={outcome.ExitCode}): {outcome.Result?.ExceptionMessage ?? outcome.Stderr}");
            Assert.Contains("received no samples", outcome.Result!.ExceptionMessage ?? string.Empty);
        }
    }

    /// <summary>
    /// DDP + mixed precision with the update in the plan: two processes on one GPU against one process on the full
    /// batch, both with the library's default mixed precision (FP16 matmuls, dynamic loss scaling in the plan). The
    /// loss scaler checks the reduced gradient, so the ranks' scales and skipped steps agree. Autocast converts the
    /// GEMM operands to FP16 element by element and accumulates in FP32, so splitting the batch changes only the FP32
    /// summation order (and the GEMM algorithm each shape gets) -- measured 5.1e-5 after 12 steps against FP16's own
    /// 4.2e-3 effect, so the bound is 1e-4 -- provided both shapes' GEMMs autocast at all: measured
    /// 2026-11-24, a one-process batch-8 run of this model moves only 6.4e-5 under FP16 (batch 16: 4.1e-3), so the
    /// local batch here is 16 (global 32) and the test also checks that FP16 changed the result.
    /// </summary>
    [SkippableFact(Timeout = 400000)]
    public async Task TwoProcessDdp_CompiledUpdateWithMixedPrecision_MatchesOneProcessMixedPrecision()
    {
        string? device = Environment.GetEnvironmentVariable("AIDOTNET_TEST_DDP_GPU");
        Skip.If(string.IsNullOrWhiteSpace(device), "AIDOTNET_TEST_DDP_GPU (a CUDA_VISIBLE_DEVICES value) is not set.");
        const int samples = 64, steps = 12, initSeed = 151, dataSeed = 2027;
        WorkerSpec Spec(string backend, int rank, int world, int batch, string session, bool mixed = true) => new()
        {
            Mode = "StreamingTrain", BackendKind = backend, Rank = rank, WorldSize = world, SessionName = session,
            UseGpu = true, CudaVisibleDevicesOverride = device, SampleCount = samples, LocalBatchSize = batch,
            MaxSteps = steps, DataSeed = dataSeed, InitWeightSeed = initSeed, CompiledUpdate = world > 1,
            MixedPrecision = mixed,
        };

        WorkerResult single, singleFp32;
        using (var w = StartWorkerProcess(Spec("SingleProcess", 0, 1, 32, "unused")))
            single = RequireSucceededResult(await WaitForWorkerAsync(w, TimeSpan.FromSeconds(120)), "1 process MP, batch 32");
        using (var w = StartWorkerProcess(Spec("SingleProcess", 0, 1, 32, "unused", mixed: false)))
            singleFp32 = RequireSucceededResult(await WaitForWorkerAsync(w, TimeSpan.FromSeconds(120)), "1 process FP32, batch 32");
        string session = "mp_cumx_" + Guid.NewGuid().ToString("N");
        using var r0 = StartWorkerProcess(Spec("SharedMemory", 0, 2, 16, session));
        using var r1 = StartWorkerProcess(Spec("SharedMemory", 1, 2, 16, session));
        var (o0, o1) = await WaitForWorkerPairAsync(r0, r1, TimeSpan.FromSeconds(150));
        foreach (var line in (o0.Stderr ?? string.Empty).Split('\n'))
            if (line.Contains("[FUSED-MISS]")) _output.WriteLine("rank 0 " + line.TrimEnd());
        var d0 = RequireSucceededResult(o0, "DDP MP rank 0");
        var d1 = RequireSucceededResult(o1, "DDP MP rank 1");

        double ranks = MaxAbsDiff(d0.FinalWeights, d1.FinalWeights);
        double vsSingle = MaxAbsDiff(single.FinalWeights, d0.FinalWeights);
        double moved = MaxAbsDiff(single.FinalWeights, InitialWorkerWeights(single.FinalWeights.Length, initSeed));
        double precisionEffect = MaxAbsDiff(single.FinalWeights, singleFp32.FinalWeights);
        _output.WriteLine($"MP device={device}: updateSteps r0={d0.CompiledUpdateSteps} r1={d1.CompiledUpdateSteps} "
            + $"updateGraphLaunches={d0.UpdateGraphLaunches} split={d0.SplitStepGraph}");
        _output.WriteLine($"MP loss scale: 1proc {single.LossScale} (overflow steps {single.OverflowSteps}), "
            + $"rank0 {d0.LossScale} ({d0.OverflowSteps}), rank1 {d1.LossScale} ({d1.OverflowSteps})");
        _output.WriteLine($"MP max|w| diffs: rank0-rank1={ranks:E3} compiled DDP-1proc={vsSingle:E3}; moved {moved:E3}; "
            + $"MSE 1proc {single.FinalMse:F6}, DDP {d0.FinalMse:F6}, 1proc FP32 {singleFp32.FinalMse:F6}; "
            + $"FP16 effect (1proc MP - 1proc FP32) {precisionEffect:E3}; DDP MP - 1proc FP32 {MaxAbsDiff(d0.FinalWeights, singleFp32.FinalWeights):E3}");

        Assert.True(d0.CompiledUpdateSteps == steps && d1.CompiledUpdateSteps == steps,
            $"the in-plan update ran {d0.CompiledUpdateSteps} / {d1.CompiledUpdateSteps} of {steps} steps");
        Assert.True(d0.SplitStepGraph && d0.UpdateGraphLaunches > 0, "the update did not run as the captured update graph");
        Assert.True(d0.LossScale > 0 && single.LossScale > 0, "no loss scaler state was read");
        Assert.Equal(d0.LossScale, d1.LossScale);
        Assert.Equal(d0.OverflowSteps, d1.OverflowSteps);
        Assert.Equal(single.LossScale, d0.LossScale);
        Assert.True(moved > 1e-2, "training must move the weights");
        Assert.True(ranks < 1e-6, $"MP DDP ranks diverged by {ranks}");
        Assert.True(precisionEffect > 1e-3, $"FP16 moved the one-process run by only {precisionEffect}: its GEMMs did not autocast");
        Assert.True(vsSingle < 1e-4, $"MP DDP diverged from one MP process by {vsSingle}");
    }

    private static float[] InitialWorkerWeights(int length, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var w = new float[length];
        for (int i = 0; i < length; i++) w[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
        return w;
    }

    #endregion

    #region (b) Multi-Process Cross-World-Size Checkpoint Resume (2->1 and 1->2 on Real GPUs)

    [SkippableFact(Timeout = 240000)]
    public async Task TwoProcess_CrossWorldSizeCheckpointResume_OnRealGpus_MatchesUninterruptedRun()
    {
        var gpus = DetectedNvidiaGpus.Value;
        Skip.If(gpus.Count < 2, $"Requires >=2 NVIDIA GPUs; found {gpus.Count}.");

        // Uninterrupted 8-step 1-process GPU baseline (B=16)
        WorkerResult uninterrupted;
        using (var straight = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SingleProcess",
            Rank = 0,
            WorldSize = 1,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 16,
            MaxSteps = 8,
            DataSeed = 9090,
            InitWeightSeed = 333,
        }))
        {
            uninterrupted = RequireSucceededResult(
                await WaitForWorkerAsync(straight, TimeSpan.FromSeconds(90)),
                "Uninterrupted 1-GPU");
        }

        // Case A: 2-process GPU (ZeRO2, B0=8, B1=8) for 4 steps -> resume on 1-process GPU (B=16) to step 8
        string ckpt2To1 = Path.Combine(_tempRoot, "mp_ckpt_2to1");
        string shm2To1 = "mp_2to1_" + Guid.NewGuid().ToString("N");
        using (var p0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "ZeRO2",
            Rank = 0,
            WorldSize = 2,
            SessionName = shm2To1,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 4,
            DataSeed = 9090,
            InitWeightSeed = 333,
            CheckpointDir = ckpt2To1,
            SaveFrequency = 4,
        }))
        using (var p1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "ZeRO2",
            Rank = 1,
            WorldSize = 2,
            SessionName = shm2To1,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 4,
            DataSeed = 9090,
            InitWeightSeed = 333,
            CheckpointDir = ckpt2To1,
            SaveFrequency = 4,
        }))
        {
            var (ph0, ph1) = await WaitForWorkerPairAsync(p0, p1, TimeSpan.FromSeconds(90));
            Assert.True(ph0.ExitCode == 0 && ph0.Result is { Succeeded: true },
                $"2->1 Phase 1 Rank 0 failed: {ph0.Result?.ExceptionMessage ?? ph0.Stderr}");
            Assert.True(ph1.ExitCode == 0 && ph1.Result is { Succeeded: true },
                $"2->1 Phase 1 Rank 1 failed: {ph1.Result?.ExceptionMessage ?? ph1.Stderr}");
        }

        using (var resume1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SingleProcess",
            Rank = 0,
            WorldSize = 1,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 16,
            MaxSteps = 8,
            DataSeed = 9090,
            UseScrambledInit = true,
            CheckpointDir = ckpt2To1,
            SaveFrequency = 100,
            ResumeFromCheckpoint = true,
        }))
        {
            var r = RequireSucceededResult(
                await WaitForWorkerAsync(resume1, TimeSpan.FromSeconds(90)),
                "2->1 Phase 2");
            Assert.True(MaxAbsDiff(uninterrupted.FinalWeights, r.FinalWeights) < 1e-3,
                $"Multi-process 2->1 GPU resume diverged by {MaxAbsDiff(uninterrupted.FinalWeights, r.FinalWeights)}.");
            Assert.Equal(uninterrupted.FinalLearningRate, r.FinalLearningRate, 9);
        }

        // Case B: 1-process GPU (B=16) for 4 steps -> resume on 2-process GPU (FSDP, uneven B0=4, B1=12) to step 8
        string ckpt1To2 = Path.Combine(_tempRoot, "mp_ckpt_1to2");
        using (var singlePhase1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SingleProcess",
            Rank = 0,
            WorldSize = 1,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 16,
            MaxSteps = 4,
            DataSeed = 9090,
            InitWeightSeed = 333,
            CheckpointDir = ckpt1To2,
            SaveFrequency = 4,
        }))
        {
            var (c, r, _, e) = await WaitForWorkerAsync(singlePhase1, TimeSpan.FromSeconds(90));
            Assert.True(c == 0 && r is { Succeeded: true }, $"1->2 Phase 1 failed: {r?.ExceptionMessage ?? e}");
        }

        string shm1To2 = "mp_1to2_" + Guid.NewGuid().ToString("N");
        using (var r0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "FSDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = shm1To2,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 4, // RTX 3080 takes 4
            MaxSteps = 8,
            DataSeed = 9090,
            UseScrambledInit = true,
            CheckpointDir = ckpt1To2,
            SaveFrequency = 100,
            ResumeFromCheckpoint = true,
        }))
        using (var r1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "FSDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = shm1To2,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 32,
            LocalBatchSize = 12, // RTX 3090 takes 12
            MaxSteps = 8,
            DataSeed = 9090,
            UseScrambledInit = true,
            CheckpointDir = ckpt1To2,
            SaveFrequency = 100,
            ResumeFromCheckpoint = true,
        }))
        {
            var (rb0, rb1) = await WaitForWorkerPairAsync(r0, r1, TimeSpan.FromSeconds(90));
            var rbRes0 = RequireSucceededResult(rb0, "1->2 Phase 2 Rank 0");
            var rbRes1 = RequireSucceededResult(rb1, "1->2 Phase 2 Rank 1");

            Assert.True(MaxAbsDiff(rbRes0.FinalWeights, rbRes1.FinalWeights) < 1e-6);
            Assert.True(MaxAbsDiff(uninterrupted.FinalWeights, rbRes0.FinalWeights) < 1e-3,
                $"Multi-process 1->2 GPU FSDP resume diverged by {MaxAbsDiff(uninterrupted.FinalWeights, rbRes0.FinalWeights)}.");
        }
    }

    [SkippableFact(Timeout = 240000)]
    public async Task TwoProcess_SequentialMultiCheckpointGpuSaveStepSaveResume_MatchesUninterruptedRun()
    {
        var gpus = DetectedNvidiaGpus.Value;
        Skip.If(gpus.Count < 2, $"Requires >=2 NVIDIA GPUs; found {gpus.Count}.");

        // Uninterrupted 8-step 2-process GPU DDP baseline (B0=8, B1=8 -> GlobalBatch=16)
        string refShm = "mp_multickpt_ref_" + Guid.NewGuid().ToString("N");
        WorkerResult uninterrupted;
        using (var ref0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = refShm,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 8,
            DataSeed = 6060,
            InitWeightSeed = 222,
        }))
        using (var ref1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = refShm,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 8,
            DataSeed = 6060,
            InitWeightSeed = 222,
        }))
        {
            var (u0, u1) = await WaitForWorkerPairAsync(ref0, ref1, TimeSpan.FromSeconds(90));
            uninterrupted = RequireSucceededResult(u0, "Uninterrupted Rank 0");
            _ = RequireSucceededResult(u1, "Uninterrupted Rank 1");
        }

        // Phase 1: Train 4 steps with SaveFrequency = 2 so Checkpoint #1 (step 2) downloads GPU moments via HostSync,
        // steps 3..4 update GPU moments in-place (re-arming HostSync), and Checkpoint #2 (step 4) must serialize fresh step-4 moments!
        string ckptMulti = Path.Combine(_tempRoot, "mp_ckpt_sequential_multi");
        string shmP1 = "mp_multickpt_p1_" + Guid.NewGuid().ToString("N");
        WorkerResult step4Res;
        using (var p0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = shmP1,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 4,
            DataSeed = 6060,
            InitWeightSeed = 222,
            CheckpointDir = ckptMulti,
            SaveFrequency = 2,
        }))
        using (var p1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = shmP1,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 4,
            DataSeed = 6060,
            InitWeightSeed = 222,
            CheckpointDir = ckptMulti,
            SaveFrequency = 2,
        }))
        {
            var (ph0, ph1) = await WaitForWorkerPairAsync(p0, p1, TimeSpan.FromSeconds(90));
            step4Res = RequireSucceededResult(ph0, "Multi-ckpt Phase 1 Rank 0");
            _ = RequireSucceededResult(ph1, "Multi-ckpt Phase 1 Rank 1");
        }

        var savedPhase1Files = Directory.GetFiles(ckptMulti, "*.json")
            .Where(f => f.IndexOf(".tmp", StringComparison.OrdinalIgnoreCase) < 0)
            .ToArray();
        Assert.True(savedPhase1Files.Length >= 2, $"Expected >=2 sequential checkpoints in Phase 1 (step 2 and step 4), found {savedPhase1Files.Length}.");
        Assert.True(MaxAbsDiff(step4Res.FinalWeights, uninterrupted.FinalWeights) > 1e-3,
            "Step 4 weights must differ from step 8 weights so sequential checkpoint resume verification is non-vacuous.");

        // Phase 2: Resume from Checkpoint #2 (step 4) on 2 GPUs with SaveFrequency = 2 to MaxSteps = 8
        // (exercises Deserialize GPU moment promotion -> step 6 Checkpoint #3 -> step 8 Checkpoint #4!)
        string shmP2 = "mp_multickpt_p2_" + Guid.NewGuid().ToString("N");
        using (var r0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = shmP2,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 8,
            DataSeed = 6060,
            UseScrambledInit = true,
            CheckpointDir = ckptMulti,
            SaveFrequency = 2,
            ResumeFromCheckpoint = true,
        }))
        using (var r1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = shmP2,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 32,
            LocalBatchSize = 8,
            MaxSteps = 8,
            DataSeed = 6060,
            UseScrambledInit = true,
            CheckpointDir = ckptMulti,
            SaveFrequency = 2,
            ResumeFromCheckpoint = true,
        }))
        {
            var (res0, res1) = await WaitForWorkerPairAsync(r0, r1, TimeSpan.FromSeconds(90));
            var phase2Res0 = RequireSucceededResult(res0, "Multi-ckpt Phase 2 Rank 0");
            var phase2Res1 = RequireSucceededResult(res1, "Multi-ckpt Phase 2 Rank 1");

            Assert.True(MaxAbsDiff(phase2Res0.FinalWeights, phase2Res1.FinalWeights) < 1e-6);
            double diff = MaxAbsDiff(uninterrupted.FinalWeights, phase2Res0.FinalWeights);
            _output.WriteLine($"Sequential multi-checkpoint GPU save(2)->step->save(4)->resume->save(6)->save(8) MaxWeightDiff vs uninterrupted = {diff:E3}");
            Assert.True(diff < 1e-4,
                $"Sequential multi-checkpoint GPU save->step->save->resume diverged from uninterrupted 2-GPU run by {diff}.");
            Assert.Equal(uninterrupted.FinalLearningRate, phase2Res0.FinalLearningRate, 9);
        }
    }

    #endregion

    #region (c) Mid-Run Rank Kill & Fault-Tolerant Checkpoint Resume

    [SkippableFact(Timeout = 240000)]
    public async Task MidRunRankKill_Rank0DetectsDeadPeerPidQuicklyAndResumesCleanlyToMaxSteps()
    {
        var gpus = DetectedNvidiaGpus.Value;
        Skip.If(gpus.Count < 2, $"Requires >=2 NVIDIA GPUs; found {gpus.Count}.");

        // Reference uninterrupted 10-step 2-GPU run (GlobalBatch = 8)
        string refShm = "mp_kill_ref_" + Guid.NewGuid().ToString("N");
        WorkerResult expectedRef;
        using (var ref0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = refShm,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 40,
            LocalBatchSize = 4,
            MaxSteps = 10,
            DataSeed = 7171,
            InitWeightSeed = 444,
        }))
        using (var ref1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = refShm,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 40,
            LocalBatchSize = 4,
            MaxSteps = 10,
            DataSeed = 7171,
            InitWeightSeed = 444,
        }))
        {
            var (refRes0, refRes1) = await WaitForWorkerPairAsync(ref0, ref1, TimeSpan.FromSeconds(90));
            expectedRef = RequireSucceededResult(refRes0, "Reference Rank 0");
            _ = RequireSucceededResult(refRes1, "Reference Rank 1");
        }

        // Phase 1: Spawn Rank 0 + Rank 1 with SampleDelayMs = 45 (~180ms/step) and SaveFrequency = 2.
        // Wait until >=1 atomic checkpoint JSON file is published, then kill Rank 1 mid-run!
        string ckptDir = Path.Combine(_tempRoot, "mp_kill_ckpt");
        string killShm = "mp_kill_p1_" + Guid.NewGuid().ToString("N");

        using (var rank0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = killShm,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 40,
            LocalBatchSize = 4,
            MaxSteps = 10,
            DataSeed = 7171,
            InitWeightSeed = 444,
            SampleDelayMs = 45,
            CheckpointDir = ckptDir,
            SaveFrequency = 2,
        }))
        using (var rank1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = killShm,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 40,
            LocalBatchSize = 4,
            MaxSteps = 10,
            DataSeed = 7171,
            InitWeightSeed = 444,
            SampleDelayMs = 45,
            CheckpointDir = ckptDir,
            SaveFrequency = 2,
        }))
        {
            // Poll checkpoint directory until Rank 0 atomically publishes >=1 checkpoint JSON
            long waitStart = Stopwatch.GetTimestamp();
            while (true)
            {
                if (Directory.Exists(ckptDir))
                {
                    var committed = Directory.GetFiles(ckptDir, "*.json")
                        .Where(f => f.IndexOf(".tmp", StringComparison.OrdinalIgnoreCase) < 0)
                        .ToArray();
                    if (committed.Length >= 1)
                    {
                        break;
                    }
                }

                if (rank0.Process.HasExited || rank1.Process.HasExited)
                {
                    var (_, r0Early, _, err0Early) = await WaitForWorkerAsync(rank0, TimeSpan.FromSeconds(5));
                    throw new InvalidOperationException(
                        $"Worker exited before saving first checkpoint: {r0Early?.ExceptionMessage ?? err0Early}");
                }

                double waitedSec = (Stopwatch.GetTimestamp() - waitStart) / (double)Stopwatch.Frequency;
                if (waitedSec > 30.0)
                {
                    throw new TimeoutException("Timed out waiting for first auto-checkpoint before killing Rank 1.");
                }

                await Task.Delay(25);
            }

            // Kill Rank 1 abruptly mid-run!
            long killTicks = Stopwatch.GetTimestamp();
            rank1.Process.Kill(entireProcessTree: true);

            // Rank 0 MUST detect dead peer PID and fail fast with IOException within seconds (not 120s timeout!)
            var (r0ExitCode, r0Res, _, r0Stderr) = await WaitForWorkerAsync(rank0, TimeSpan.FromSeconds(15));
            double detectSeconds = (Stopwatch.GetTimestamp() - killTicks) / (double)Stopwatch.Frequency;
            _output.WriteLine($"Rank 0 detected killed Rank 1 (PID {rank1.Process.Id}) in {detectSeconds * 1000.0:F1} ms.");

            Assert.NotEqual(0, r0ExitCode);
            Assert.True(detectSeconds < 10.0, $"Rank 0 took too long ({detectSeconds:F2}s) to detect dead peer.");
            var killedRank0Result = Assert.IsType<WorkerResult>(r0Res);
            Assert.False(killedRank0Result.Succeeded);
            Assert.Contains("System.IO.IOException", killedRank0Result.ExceptionChainTypes ?? string.Empty, StringComparison.Ordinal);
        }

        // Phase 2: Respawn Rank 0 + Rank 1 with ResumeFromCheckpoint = true from scrambled weights and complete to MaxSteps=10!
        string resumeShm = "mp_kill_p2_" + Guid.NewGuid().ToString("N");
        using (var res0 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 0,
            WorldSize = 2,
            SessionName = resumeShm,
            UseGpu = true,
            PhysicalGpuIndex = 0,
            SampleCount = 40,
            LocalBatchSize = 4,
            MaxSteps = 10,
            DataSeed = 7171,
            UseScrambledInit = true,
            SampleDelayMs = 0,
            CheckpointDir = ckptDir,
            SaveFrequency = 100,
            ResumeFromCheckpoint = true,
        }))
        using (var res1 = StartWorkerProcess(new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = "SharedMemory",
            Strategy = "DDP",
            Rank = 1,
            WorldSize = 2,
            SessionName = resumeShm,
            UseGpu = true,
            PhysicalGpuIndex = 1,
            SampleCount = 40,
            LocalBatchSize = 4,
            MaxSteps = 10,
            DataSeed = 7171,
            UseScrambledInit = true,
            SampleDelayMs = 0,
            CheckpointDir = ckptDir,
            SaveFrequency = 100,
            ResumeFromCheckpoint = true,
        }))
        {
            var (rec0, rec1) = await WaitForWorkerPairAsync(res0, res1, TimeSpan.FromSeconds(90));
            var recRes0 = RequireSucceededResult(rec0, "Respawned Rank 0");
            var recRes1 = RequireSucceededResult(rec1, "Respawned Rank 1");

            Assert.True(MaxAbsDiff(recRes0.FinalWeights, recRes1.FinalWeights) < 1e-6);
            double diffVsClean = MaxAbsDiff(expectedRef.FinalWeights, recRes0.FinalWeights);
            _output.WriteLine($"Kill & Resume recovered to MaxSteps=10 cleanly; MaxWeightDiff vs uninterrupted = {diffVsClean:E3}");
            Assert.True(diffVsClean < 1e-4,
                $"Recovered run after Rank 1 kill diverged from uninterrupted 2-GPU run by {diffVsClean}.");
        }
    }

    #endregion

    #region (d) 2-Process 2-GPU Benchmark (SharedMemory + Gloo TCP) vs PyTorch DDP (gloo)

    private async Task<(WorkerResult Rank0, WorkerResult Rank1)> RunBenchmarkArmAsync(
        string label, string backendKind, int b0, int b1, int bucketBytes, int warmup, int timed, int[] seeds,
        bool disableFused, bool float64)
    {
        (int ExitCode, WorkerResult? Result, string Stdout, string Stderr) f0 = default;
        (int ExitCode, WorkerResult? Result, string Stdout, string Stderr) f1 = default;

        int maxAttempts = backendKind == "GlooTcp" ? 3 : 1;
        for (int attempt = 1; attempt <= maxAttempts; attempt++)
        {
            string sessionName = "bench_" + Guid.NewGuid().ToString("N");
            int basePort = backendKind == "GlooTcp" ? FindFreePortPair() : 29500;

            using var w0 = StartWorkerProcess(new WorkerSpec
            {
                Mode = "Benchmark4LayerMlp",
                BackendKind = backendKind,
                Rank = 0,
                WorldSize = 2,
                SessionName = sessionName,
                MasterPort = basePort,
                UseGpu = true,
                PhysicalGpuIndex = 0, // RTX 3080
                LocalBatchSize = b0,
                GlobalBatchSizeForBenchmark = b0 + b1,
                GradientBucketSizeBytes = bucketBytes,
                OverlapCommunication = true,
                WarmupSteps = warmup,
                TimedSteps = timed,
                BenchmarkSeeds = seeds,
                DisableFusedSession = disableFused,
                Float64 = float64,
            });
            using var w1 = StartWorkerProcess(new WorkerSpec
            {
                Mode = "Benchmark4LayerMlp",
                BackendKind = backendKind,
                Rank = 1,
                WorldSize = 2,
                SessionName = sessionName,
                MasterPort = basePort,
                UseGpu = true,
                PhysicalGpuIndex = 1, // RTX 3090
                LocalBatchSize = b1,
                GlobalBatchSizeForBenchmark = b0 + b1,
                GradientBucketSizeBytes = bucketBytes,
                OverlapCommunication = true,
                WarmupSteps = warmup,
                TimedSteps = timed,
                BenchmarkSeeds = seeds,
                DisableFusedSession = disableFused,
                Float64 = float64,
            });

            (f0, f1) = await WaitForWorkerPairAsync(w0, w1, TimeSpan.FromSeconds(180));
            if (f0.ExitCode == 0 && f0.Result is { Succeeded: true } &&
                f1.ExitCode == 0 && f1.Result is { Succeeded: true })
            {
                break;
            }

            string combinedErr = $"{f0.Result?.ExceptionChainTypes} {f0.Result?.ExceptionMessage} {f1.Result?.ExceptionChainTypes} {f1.Result?.ExceptionMessage}";
            if (attempt < maxAttempts && combinedErr.IndexOf("SocketException", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _output.WriteLine($"[Retry {attempt}/{maxAttempts}] {label} transient TCP port collision on {basePort}; retrying with fresh port pair.");
                continue;
            }

            break;
        }

        return (RequireSucceededResult(f0, $"{label} Rank 0"), RequireSucceededResult(f1, $"{label} Rank 1"));
    }

    [SkippableFact(Timeout = 600000)]
    public async Task Benchmark_TwoProcessTwoGpu_SharedMemoryAndGlooTcp_OutputsRawStopwatchMetrics()
    {
        var gpus = DetectedNvidiaGpus.Value;
        Skip.If(gpus.Count < 2, $"Requires >=2 NVIDIA GPUs; found {gpus.Count}.");

        bool fullSweep = string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_DIST_BENCH_FULL"), "1", StringComparison.Ordinal)
            || !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("AIDOTNET_DIST_BENCH_OUT"));
        bool disableFused = string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_DIST_BENCH_DISABLE_FUSED"), "1", StringComparison.Ordinal);
        bool controlOnly = string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_DIST_BENCH_CONTROL_ONLY"), "1", StringComparison.Ordinal);
        int warmupSteps = fullSweep ? 5 : 2;
        int timedSteps = fullSweep ? 30 : 3;
        int[] benchSeeds = fullSweep ? new[] { 101, 202, 303 } : new[] { 101 };

        var allCases = new (string Label, string BackendKind, int B0, int B1, int BucketBytes)[]
        {
            ("SharedMemory_Homogeneous_32_32_Cap25MB", "SharedMemory", 32, 32, 25 * 1024 * 1024),
            ("SharedMemory_Heterogeneous_16_48_Cap25MB", "SharedMemory", 16, 48, 25 * 1024 * 1024),
            ("SharedMemory_Homogeneous_32_32_Cap8MB", "SharedMemory", 32, 32, 8 * 1024 * 1024),
            ("SharedMemory_Heterogeneous_16_48_Cap8MB", "SharedMemory", 16, 48, 8 * 1024 * 1024),
            ("GlooTcp_Homogeneous_32_32_Cap25MB", "GlooTcp", 32, 32, 25 * 1024 * 1024),
            ("GlooTcp_Heterogeneous_16_48_Cap25MB", "GlooTcp", 16, 48, 25 * 1024 * 1024),
            ("GlooTcp_Homogeneous_32_32_Cap8MB", "GlooTcp", 32, 32, 8 * 1024 * 1024),
            ("GlooTcp_Heterogeneous_16_48_Cap8MB", "GlooTcp", 16, 48, 8 * 1024 * 1024),
        };
        var cases = controlOnly
            ? allCases.Where(c => c.B0 == 32 && c.B1 == 32 && c.BucketBytes == 25 * 1024 * 1024).ToArray()
            : allCases;

        var armSummaries = new List<Dictionary<string, object>>();

        foreach (var arm in cases)
        {
            int globalBs = arm.B0 + arm.B1;
            var (r0, r1) = await RunBenchmarkArmAsync(
                arm.Label, arm.BackendKind, arm.B0, arm.B1, arm.BucketBytes, warmupSteps, timedSteps, benchSeeds, disableFused, float64: false);
            Assert.True(r0.SupportsGpu && r1.SupportsGpu);
            Assert.Equal(benchSeeds.Length, r0.BenchmarkRecords.Count);
            Assert.Equal(benchSeeds.Length, r1.BenchmarkRecords.Count);
            Assert.Equal(12_590_080, r0.BenchmarkRecords[0].ParamCount);

            var globalStepMs = new List<double>();
            var globalTput = new List<double>();
            var rank0CommMs = new List<double>();
            var rank0ExposedMs = new List<double>();
            var rank0CommShare = new List<double>();

            for (int s = 0; s < r0.BenchmarkRecords.Count; s++)
            {
                var s0 = r0.BenchmarkRecords[s];
                var s1 = r1.BenchmarkRecords[s];
                for (int i = 0; i < s0.StepMs.Length; i++)
                {
                    double maxStep = Math.Max(s0.StepMs[i], s1.StepMs[i]);
                    globalStepMs.Add(maxStep);
                    globalTput.Add(globalBs / (maxStep / 1000.0));
                    rank0CommMs.Add(s0.CommMs[i]);
                    rank0ExposedMs.Add(s0.ExposedCommMs[i]);
                    rank0CommShare.Add(s0.CommShare[i]);
                }
            }

            var stepStats = Summarize(globalStepMs);
            var tputStats = Summarize(globalTput);
            var commStats = Summarize(rank0CommMs);
            var expStats = Summarize(rank0ExposedMs);
            var shareStats = Summarize(rank0CommShare);

            _output.WriteLine(
                $"[AiDotNet 2-GPU {arm.Label}] " +
                $"step_ms median={stepStats.Median:F3} (IQR={stepStats.Iqr:F3}, p95={stepStats.P95:F3}, mean±SD={stepStats.Mean:F3}±{stepStats.Sd:F3}), " +
                $"comm_ms median={commStats.Median:F3} (exposed={expStats.Median:F3}), " +
                $"comm_share median={shareStats.Median * 100.0:F1}%, " +
                $"throughput median={tputStats.Median:F1} samples/s");

            Assert.True(stepStats.Median > 0.0 && !double.IsNaN(stepStats.Median));
            Assert.True(tputStats.Median > 0.0 && !double.IsNaN(tputStats.Median));

            armSummaries.Add(new Dictionary<string, object>
            {
                ["label"] = arm.Label,
                ["backend"] = arm.BackendKind,
                ["execution_mode"] = disableFused ? "eager_tape_control" : "fused_session_default",
                ["disable_fused_session"] = disableFused,
                ["batch_per_rank"] = new[] { arm.B0, arm.B1 },
                ["global_batch_size"] = globalBs,
                ["bucket_size_bytes"] = arm.BucketBytes,
                ["gpu_0"] = gpus[0],
                ["gpu_1"] = gpus[1],
                ["step_ms_median"] = stepStats.Median,
                ["step_ms_iqr"] = stepStats.Iqr,
                ["step_ms_p95"] = stepStats.P95,
                ["step_ms_mean"] = stepStats.Mean,
                ["step_ms_sd"] = stepStats.Sd,
                ["comm_ms_median"] = commStats.Median,
                ["comm_ms_iqr"] = commStats.Iqr,
                ["exposed_comm_ms_median"] = expStats.Median,
                ["comm_share_median"] = shareStats.Median,
                ["throughput_samples_per_sec_median"] = tputStats.Median,
                ["throughput_samples_per_sec_iqr"] = tputStats.Iqr,
                ["raw_rank0"] = r0.BenchmarkRecords,
                ["raw_rank1"] = r1.BenchmarkRecords,
            });
        }

        // Parity arms: the same DDP run in double, compared by bench_pytorch_ddp_gloo.py with a float64 PyTorch replay at
        // the FP32 tolerance on every step. FP32 runs of this model can't be gated that way: Adam divides gradients near
        // zero by eps, so one rounding difference flips a ReLU and sends the run along a second trajectory 1e-5..7e-5 away
        // (PyTorch's own FP32 runs do this on some seeds). The FP32 arms above measure throughput; their losses are reported.
        var parityArms = new (string Label, string BackendKind, int B0, int B1)[]
        {
            ("Float64Parity_SharedMemory_Homogeneous_32_32", "SharedMemory", 32, 32),
            ("Float64Parity_SharedMemory_Heterogeneous_16_48", "SharedMemory", 16, 48),
            ("Float64Parity_GlooTcp_Homogeneous_32_32", "GlooTcp", 32, 32),
            ("Float64Parity_GlooTcp_Heterogeneous_16_48", "GlooTcp", 16, 48),
        };
        var paritySummaries = new List<Dictionary<string, object>>();
        foreach (var arm in parityArms)
        {
            var (r0, r1) = await RunBenchmarkArmAsync(
                arm.Label, arm.BackendKind, arm.B0, arm.B1, 25 * 1024 * 1024, warmupSteps, timedSteps, benchSeeds, disableFused, float64: true);
            Assert.Equal(benchSeeds.Length, r0.BenchmarkRecords.Count);
            Assert.Equal(benchSeeds.Length, r1.BenchmarkRecords.Count);
            Assert.Equal(12_590_080, r0.BenchmarkRecords[0].ParamCount);
            _output.WriteLine($"[AiDotNet 2-GPU {arm.Label}] last losses: " +
                string.Join(", ", r0.BenchmarkRecords.Select(r => r.LastLoss.ToString("R", CultureInfo.InvariantCulture))));
            paritySummaries.Add(new Dictionary<string, object>
            {
                ["label"] = arm.Label,
                ["backend"] = arm.BackendKind,
                ["precision"] = "float64",
                ["batch_per_rank"] = new[] { arm.B0, arm.B1 },
                ["global_batch_size"] = arm.B0 + arm.B1,
                ["bucket_size_bytes"] = 25 * 1024 * 1024,
                ["raw_rank0"] = r0.BenchmarkRecords,
                ["raw_rank1"] = r1.BenchmarkRecords,
            });
        }

        var ledger = new Dictionary<string, object>
        {
            ["benchmark"] = "AiDotNet 2-Process 2-GPU Distributed Benchmark (RTX 3080 + RTX 3090)",
            ["timestamp_utc"] = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture),
            ["model_spec"] = new Dictionary<string, object>
            {
                ["Architecture"] = "4-Layer MLP (1024->2048->2048->2048->1024, ReLU, FP32)",
                ["CheckpointInit"] = "RandomSeededInit (ScaledUniform, Untrained Throughput Benchmark)",
                ["L"] = 4,
                ["D"] = 2048,
                ["InputDim"] = 1024,
                ["OutputDim"] = 1024,
                ["V"] = 0,
                ["ContextLength"] = 1,
                ["Params"] = 12_590_080,
                ["ParamBytesFp32"] = 50_360_320,
                ["Optimizer"] = "AdamOptimizer(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8)",
                ["Loss"] = "MeanSquaredErrorLoss(sample-weighted across ranks)",
                ["Tf32"] = false,
            },
            ["protocol"] = new Dictionary<string, object>
            {
                ["mode"] = fullSweep ? "full_3seed_90step" : "ci_smoke_1seed_3step",
                ["execution_mode"] = disableFused ? "eager_tape_control" : "fused_session_default",
                ["disable_fused_session"] = disableFused,
                ["control_only"] = controlOnly,
                ["warmup_steps"] = warmupSteps,
                ["timed_steps_per_seed"] = timedSteps,
                ["seeds"] = benchSeeds,
                ["total_timed_steps_per_arm"] = timedSteps * benchSeeds.Length,
                ["timing_method"] = "DirectGpuTensorEngine.GetBackend().Synchronize() + raw Stopwatch.GetTimestamp()",
            },
            ["runs"] = armSummaries,
            ["parity_runs"] = paritySummaries,
        };

        string outJson = JsonConvert.SerializeObject(ledger, Formatting.Indented);
        string localLedgerPath = Path.Combine(_tempRoot, "aidotnet_2gpu_bench_results.json");
        File.WriteAllText(localLedgerPath, outJson);

        string? optionalOutPath = Environment.GetEnvironmentVariable("AIDOTNET_DIST_BENCH_OUT");
        if (!string.IsNullOrWhiteSpace(optionalOutPath))
        {
            string? dir = Path.GetDirectoryName(optionalOutPath);
            if (!string.IsNullOrWhiteSpace(dir))
            {
                Directory.CreateDirectory(dir);
            }

            File.WriteAllText(optionalOutPath, outJson);
            _output.WriteLine($"Saved AiDotNet 2-GPU benchmark JSON ledger to: {optionalOutPath}");
        }
    }

    #endregion

    #region (e) Two-Process CPU Acceptance (no GPU required, issue #2554)

    // The tests above need two NVIDIA GPUs and skip without them. These run the same acceptance checks with two
    // real operating-system processes on the CPU, so they execute on any machine and in CI.

    private static WorkerSpec CpuSpec(
        int rank,
        int worldSize,
        string backendKind,
        string sessionName,
        int masterPort,
        int localBatchSize,
        long maxSteps,
        int dataSeed,
        int initWeightSeed,
        string strategy = "DDP",
        int sampleCount = 32,
        string? checkpointDir = null,
        int saveFrequency = 0,
        bool resume = false,
        int sampleDelayMs = 0)
    {
        return new WorkerSpec
        {
            Mode = "StreamingTrain",
            BackendKind = worldSize == 1 ? "SingleProcess" : backendKind,
            Strategy = strategy,
            Rank = rank,
            WorldSize = worldSize,
            SessionName = sessionName,
            MasterPort = masterPort,
            UseGpu = false,
            SampleCount = sampleCount,
            LocalBatchSize = localBatchSize,
            MaxSteps = maxSteps,
            DataSeed = dataSeed,
            InitWeightSeed = initWeightSeed,
            // A resumed worker starts from scrambled weights, so matching the reference proves the checkpoint was read.
            UseScrambledInit = resume,
            CheckpointDir = checkpointDir,
            SaveFrequency = saveFrequency,
            ResumeFromCheckpoint = resume,
            SampleDelayMs = sampleDelayMs,
        };
    }

    // Each of these tests runs several phases of up to 90 s. Their sum is held under the 240 s xunit timeout by a
    // budget for the whole test: a phase waits for what is left of it, and the watchdog kills the workers when it
    // runs out.
    private static readonly TimeSpan CpuTestWorkerBudget = TimeSpan.FromSeconds(200);
    private static readonly TimeSpan CpuPhaseLimit = TimeSpan.FromSeconds(90);

    // Bound on the weight difference between runs that take the same steps but sum the gradient in a different
    // order (two halves reduced across processes against one batch, or a different world size before and after a
    // resume). The weights are of order 0.3 and Adam at a learning rate of 0.015 moves each by up to about 0.015 per
    // step, so 1e-5 is under a thousandth of one step; the measured difference is 2.5e-7 to 7.6e-7 and depends on
    // the SIMD width of the machine. A rank that dropped or repeated a sample, or a resume that lost its place, is
    // off by orders of magnitude more, and each test proves that with a control run. Do not widen this to make a
    // failure pass: a difference above it is a finding.
    private const double SameStepsDifferentSummationOrderBound = 1e-5;

    private async Task<WorkerResult> RunOneCpuProcessAsync(WorkerSpec spec, string context)
    {
        using var worker = StartWorkerProcess(spec);
        return RequireSucceededResult(await WaitForWorkerAsync(worker, PhaseTimeout(CpuPhaseLimit)), context);
    }

    private async Task<(WorkerResult Rank0, WorkerResult Rank1)> RunTwoCpuProcessesAsync(
        WorkerSpec rank0Spec,
        WorkerSpec rank1Spec,
        string context)
    {
        using var rank0 = StartWorkerProcess(rank0Spec);
        using var rank1 = StartWorkerProcess(rank1Spec);
        var (outcome0, outcome1) = await WaitForWorkerPairAsync(rank0, rank1, PhaseTimeout(CpuPhaseLimit));
        var result0 = RequireSucceededResult(outcome0, context + " rank 0");
        var result1 = RequireSucceededResult(outcome1, context + " rank 1");
        Assert.NotEqual(result0.ProcessId, result1.ProcessId);
        return (result0, result1);
    }

    private static void SaveCheckpointWithoutAdamMoments(string sourceDir, string targetDir)
    {
        var source = new CheckpointManager<float, Tensor<float>, Tensor<float>>(sourceDir);
        var checkpoint = source.LoadLatestCheckpoint() ?? throw new InvalidOperationException("Missing source checkpoint.");
        var adam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model: null);
        checkpoint.RestoreOptimizer(adam);
        // Keep Adam's scalar step, scheduler and options. Only the tensor slots holding its moments are omitted.
        byte[] withoutMoments = adam.SerializeWithConsolidatedTapeStates(consolidatedStates: null);
        Assert.True(withoutMoments.Length < checkpoint.OptimizerData.Length);

        Directory.CreateDirectory(targetDir);
        foreach (string file in Directory.GetFiles(sourceDir))
            File.Copy(file, Path.Combine(targetDir, Path.GetFileName(file)));

        // Replace only the optimizer payload in the copied checkpoint. In particular, keep the training
        // model's original state bytes, including its training mode and stochastic-layer state.
        Assert.True(checkpoint.OptimizerDataInSidecar);
        string sourcePath = source.ListCheckpoints().Single(item => item.CheckpointId == checkpoint.CheckpointId).FilePath
            ?? throw new InvalidOperationException("Missing checkpoint manifest path.");
        string manifest = Path.Combine(targetDir, Path.GetFileName(sourcePath));
        var header = JObject.Parse(File.ReadAllText(manifest));
        var optimizerState = Assert.IsType<JObject>(header[nameof(checkpoint.OptimizerState)]);
        optimizerState["SerializedStateLengthBytes"] = withoutMoments.Length;
        File.WriteAllBytes(manifest + ".optim", withoutMoments);
        File.WriteAllText(manifest, header.ToString(Formatting.Indented));
    }

    /// <summary>
    /// Copies a checkpoint directory and sets the named metadata values of every checkpoint in the copy to zero.
    /// </summary>
    private static string CopyCheckpointsWithMetadataZeroed(string sourceDir, string targetDir, params string[] metadataKeys)
    {
        Directory.CreateDirectory(targetDir);
        int rewritten = 0;
        foreach (string file in Directory.GetFiles(sourceDir))
        {
            string target = Path.Combine(targetDir, Path.GetFileName(file));
            if (!file.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
            {
                File.Copy(file, target);
                continue;
            }

            JToken root = JToken.Parse(File.ReadAllText(file));
            if (root is JContainer container)
            {
                foreach (JProperty property in container.Descendants().OfType<JProperty>().ToList())
                {
                    if (metadataKeys.Contains(property.Name, StringComparer.Ordinal))
                    {
                        property.Value = new JValue(0);
                        rewritten++;
                    }
                }
            }

            File.WriteAllText(target, root.ToString(Formatting.Indented));
        }

        Assert.True(rewritten >= metadataKeys.Length,
            $"Expected to rewrite {string.Join(", ", metadataKeys)} in the checkpoints under {sourceDir}; rewrote {rewritten} values.");
        return targetDir;
    }

    [Theory(Timeout = 240000)]
    [InlineData("SharedMemory")]
    [InlineData("GlooTcp")]
    public async Task TwoProcessCpu_Streaming_ReproducesTheOneProcessRunAtTheSameGlobalBatch(string backendKind)
    {
        ArmWorkerBudget(CpuTestWorkerBudget);
        const int dataSeed = 2026;
        const int initSeed = 88;

        var single = await RunOneCpuProcessAsync(
            CpuSpec(0, 1, backendKind, string.Empty, 0, localBatchSize: 16, maxSteps: 8, dataSeed, initSeed),
            "One-process CPU");
        Assert.True(single.FinalMse < single.InitialMse, "The one-process reference did not train.");

        string session = "mp_cpu_" + Guid.NewGuid().ToString("N");
        int port = backendKind == "GlooTcp" ? FindFreePortPair() : 0;
        var (rank0, rank1) = await RunTwoCpuProcessesAsync(
            CpuSpec(0, 2, backendKind, session, port, localBatchSize: 8, maxSteps: 8, dataSeed, initSeed),
            CpuSpec(1, 2, backendKind, session, port, localBatchSize: 8, maxSteps: 8, dataSeed, initSeed),
            "Two-process CPU " + backendKind);

        // Both ranks apply the same reduced gradient, so their weights are bit-identical.
        Assert.Equal(0.0, MaxAbsDiff(rank0.FinalWeights, rank1.FinalWeights));

        // Against one process the gradient is the same sum taken in a different order (two halves of 8 reduced
        // across processes instead of one batch of 16), so the comparison is to float rounding, not bit-for-bit.
        double diff = MaxAbsDiff(single.FinalWeights, rank0.FinalWeights);
        _output.WriteLine($"{backendKind}: two processes vs one process, max weight difference {diff:E3}.");
        Assert.True(diff < SameStepsDifferentSummationOrderBound,
            $"Two CPU processes over {backendKind} differ from one process by {diff:E3}.");

        // Two processes that each trained alone on their own batches of 8 would not land here: the same worker
        // run alone at batch 8 is far from the batch-16 reference.
        var unsynchronized = await RunOneCpuProcessAsync(
            CpuSpec(0, 1, backendKind, string.Empty, 0, localBatchSize: 8, maxSteps: 8, dataSeed, initSeed),
            "One-process CPU at the per-rank batch");
        double unsynchronizedDiff = MaxAbsDiff(single.FinalWeights, unsynchronized.FinalWeights);
        Assert.True(unsynchronizedDiff > 100.0 * SameStepsDifferentSummationOrderBound,
            $"A run at the per-rank batch is only {unsynchronizedDiff:E3} from the reference, so this data cannot " +
            "tell synchronized ranks from unsynchronized ones.");
    }

    [Fact(Timeout = 240000)]
    public async Task TwoProcessCpu_CheckpointResumesAcrossWorldSizes_TwoToOneAndOneToTwo()
    {
        ArmWorkerBudget(CpuTestWorkerBudget);
        const int dataSeed = 9090;
        const int initSeed = 333;

        var uninterrupted = await RunOneCpuProcessAsync(
            CpuSpec(0, 1, "SharedMemory", string.Empty, 0, localBatchSize: 16, maxSteps: 8, dataSeed, initSeed),
            "Uninterrupted one-process CPU");

        // Two processes for 4 steps, then one process resumes to step 8.
        string twoToOne = Path.Combine(_tempRoot, "cpu_ckpt_2to1");
        string session2To1 = "mp_cpu_2to1_" + Guid.NewGuid().ToString("N");
        await RunTwoCpuProcessesAsync(
            CpuSpec(0, 2, "SharedMemory", session2To1, 0, 8, maxSteps: 4, dataSeed, initSeed, checkpointDir: twoToOne, saveFrequency: 4),
            CpuSpec(1, 2, "SharedMemory", session2To1, 0, 8, maxSteps: 4, dataSeed, initSeed, checkpointDir: twoToOne, saveFrequency: 4),
            "2->1 phase 1");

        // Control, taken before anything resumes in that directory: the same checkpoint with its place in the data
        // set back to the start. A resume that restored the weights but restarted the stream trains steps 5 to 8 on
        // the wrong samples and must land far outside the bound, or the bound proves nothing about the cursor.
        string restartedCursor = CopyCheckpointsWithMetadataZeroed(
            twoToOne,
            Path.Combine(_tempRoot, "cpu_ckpt_2to1_restarted_cursor"),
            "streaming.epoch", "streaming.batch_in_epoch", "streaming.samples_in_epoch");

        string withoutMoments = Path.Combine(_tempRoot, "cpu_ckpt_2to1_without_adam_moments");
        SaveCheckpointWithoutAdamMoments(twoToOne, withoutMoments);

        var resumedOnOne = await RunOneCpuProcessAsync(
            CpuSpec(0, 1, "SharedMemory", string.Empty, 0, 16, maxSteps: 8, dataSeed, initSeed,
                checkpointDir: twoToOne, saveFrequency: 100, resume: true),
            "2->1 phase 2");
        double diff2To1 = MaxAbsDiff(uninterrupted.FinalWeights, resumedOnOne.FinalWeights);
        _output.WriteLine($"2 ranks -> 1 rank resume, max weight difference vs uninterrupted {diff2To1:E3}.");
        Assert.True(diff2To1 < SameStepsDifferentSummationOrderBound,
            $"A 2-rank checkpoint resumed on 1 rank differs from the uninterrupted run by {diff2To1:E3}.");
        Assert.Equal(uninterrupted.FinalLearningRate, resumedOnOne.FinalLearningRate, 9);

        var resumedFromRestartedCursor = await RunOneCpuProcessAsync(
            CpuSpec(0, 1, "SharedMemory", string.Empty, 0, 16, maxSteps: 8, dataSeed, initSeed,
                checkpointDir: restartedCursor, saveFrequency: 100, resume: true),
            "2->1 control with the data cursor restarted");
        double restartedCursorDiff = MaxAbsDiff(uninterrupted.FinalWeights, resumedFromRestartedCursor.FinalWeights);
        _output.WriteLine($"Control, resume with the data cursor restarted: max weight difference {restartedCursorDiff:E3}.");
        Assert.True(restartedCursorDiff > 100.0 * SameStepsDifferentSummationOrderBound,
            $"A resume that restarted the data cursor is only {restartedCursorDiff:E3} from the uninterrupted run, so " +
            "this data cannot tell a resume that kept its place from one that lost it.");

        var resumedWithoutMoments = await RunOneCpuProcessAsync(
            CpuSpec(0, 1, "SharedMemory", string.Empty, 0, 16, maxSteps: 8, dataSeed, initSeed,
                checkpointDir: withoutMoments, saveFrequency: 100, resume: true),
            "2->1 control without Adam moments");
        Assert.Equal(resumedOnOne.FinalLearningRate, resumedWithoutMoments.FinalLearningRate, 9);
        double missingMomentsDiff = MaxAbsDiff(resumedOnOne.FinalWeights, resumedWithoutMoments.FinalWeights);
        _output.WriteLine($"Control, resume without Adam moments: max weight difference {missingMomentsDiff:E3}.");
        Assert.True(missingMomentsDiff > 100.0 * SameStepsDifferentSummationOrderBound,
            $"Clearing Adam moments changed the resumed weights by only {missingMomentsDiff:E3}.");

        // One process for 4 steps, then two processes with uneven batches (4 + 12) resume to step 8.
        string oneToTwo = Path.Combine(_tempRoot, "cpu_ckpt_1to2");
        await RunOneCpuProcessAsync(
            CpuSpec(0, 1, "SharedMemory", string.Empty, 0, 16, maxSteps: 4, dataSeed, initSeed, checkpointDir: oneToTwo, saveFrequency: 4),
            "1->2 phase 1");
        string session1To2 = "mp_cpu_1to2_" + Guid.NewGuid().ToString("N");
        var (resumed0, resumed1) = await RunTwoCpuProcessesAsync(
            CpuSpec(0, 2, "SharedMemory", session1To2, 0, 4, maxSteps: 8, dataSeed, initSeed,
                checkpointDir: oneToTwo, saveFrequency: 100, resume: true),
            CpuSpec(1, 2, "SharedMemory", session1To2, 0, 12, maxSteps: 8, dataSeed, initSeed,
                checkpointDir: oneToTwo, saveFrequency: 100, resume: true),
            "1->2 phase 2");
        Assert.Equal(0.0, MaxAbsDiff(resumed0.FinalWeights, resumed1.FinalWeights));
        double diff1To2 = MaxAbsDiff(uninterrupted.FinalWeights, resumed0.FinalWeights);
        _output.WriteLine($"1 rank -> 2 ranks resume, max weight difference vs uninterrupted {diff1To2:E3}.");
        Assert.True(diff1To2 < SameStepsDifferentSummationOrderBound,
            $"A 1-rank checkpoint resumed on 2 ranks differs from the uninterrupted run by {diff1To2:E3}.");
        Assert.Equal(uninterrupted.FinalLearningRate, resumed0.FinalLearningRate, 9);
    }

    [Theory(Timeout = 240000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TwoProcessCpu_RankKilledMidRun_ResumesFromTheLastCheckpoint(bool rankInvariant)
    {
        ArmWorkerBudget(CpuTestWorkerBudget);
        const int dataSeed = 7171;
        const int initSeed = 444;

        WorkerSpec Spec(int rank, string session, string? checkpoint = null, int saveFrequency = 0, bool resume = false)
        {
            var worker = CpuSpec(rank, 2, "SharedMemory", session, 0, 4, 10, dataSeed, initSeed,
                sampleCount: 40, checkpointDir: checkpoint, saveFrequency: saveFrequency, resume: resume);
            worker.RankInvariantGradients = rankInvariant;
            return worker;
        }
        string referenceSession = "mp_cpu_kill_ref_" + Guid.NewGuid().ToString("N");
        var (reference, _) = await RunTwoCpuProcessesAsync(
            Spec(0, referenceSession), Spec(1, referenceSession),
            "Uninterrupted two-process CPU");

        string checkpointDir = Path.Combine(_tempRoot, "cpu_kill_ckpt");
        string killSession = "mp_cpu_kill_" + Guid.NewGuid().ToString("N");
        string holdMarker = Path.Combine(_tempRoot, "cpu_kill_hold");
        var rank1Spec = Spec(1, killSession, checkpointDir, saveFrequency: 2);

        // Rank 1 stops reading samples once the first checkpoint (step 2 of 10) is on disk and stays stopped, so
        // the run cannot finish and the kill below cannot come too late, however slow this machine is.
        rank1Spec.HoldAfterFirstCheckpointMarker = holdMarker;
        using (var rank0 = StartWorkerProcess(Spec(0, killSession, checkpointDir, saveFrequency: 2)))
        using (var rank1 = StartWorkerProcess(rank1Spec))
        {
            TimeSpan holdLimit = PhaseTimeout(CpuPhaseLimit);
            long waitStart = Stopwatch.GetTimestamp();
            while (!File.Exists(holdMarker + ".rank1"))
            {
                Assert.False(rank0.Process.HasExited || rank1.Process.HasExited, "A worker exited before rank 1 was held at the first checkpoint.");
                double waited = (Stopwatch.GetTimestamp() - waitStart) / (double)Stopwatch.Frequency;
                Assert.True(waited < holdLimit.TotalSeconds, "Timed out waiting for rank 1 to reach the first checkpoint.");
                await Task.Delay(25);
            }

            Assert.True(HasCompletedCheckpoint(checkpointDir), "Rank 1 was held although no checkpoint is on disk.");
            Assert.False(rank0.Process.HasExited, "Rank 0 finished although rank 1 was held before the run's end.");
            rank1.Process.Kill(entireProcessTree: true);

            // The surviving rank must notice its peer is gone and fail with the peer-loss error, not finish and
            // not wait out a collective.
            var (exitCode, survivor, _, _) = await WaitForWorkerAsync(rank0, PhaseTimeout(TimeSpan.FromSeconds(30)));
            Assert.NotEqual(0, exitCode);
            var survivorResult = Assert.IsType<WorkerResult>(survivor);
            Assert.False(survivorResult.Succeeded);
            Assert.Contains("System.IO.IOException", survivorResult.ExceptionChainTypes ?? string.Empty, StringComparison.Ordinal);
        }

        string resumeSession = "mp_cpu_kill_resume_" + Guid.NewGuid().ToString("N");
        var (recovered0, recovered1) = await RunTwoCpuProcessesAsync(
            Spec(0, resumeSession, checkpointDir, saveFrequency: 100, resume: true),
            Spec(1, resumeSession, checkpointDir, saveFrequency: 100, resume: true),
            "Resumed two-process CPU");

        Assert.Equal(0.0, MaxAbsDiff(recovered0.FinalWeights, recovered1.FinalWeights));

        // Same world size, same per-rank batches and same reduction order before and after the kill, so nothing
        // reorders a sum: the checkpoint round trip has to be exact.
        double diff = MaxAbsDiff(reference.FinalWeights, recovered0.FinalWeights);
        _output.WriteLine($"Killed rank, resumed from the last checkpoint: max weight difference vs uninterrupted {diff:E3}.");
        Assert.Equal(0.0, diff);
    }


    #endregion

#endif
}

/// <summary>Checks the dense bias a tensor-parallel partition receives on the CPU.</summary>
public sealed class TensorParallelDenseShardTests
{
    [Theory]
    [InlineData(BiasMode.Never)]
    [InlineData(BiasMode.Always)]
    public void DenseShard_CopiesOnlyTheConfiguredBias(BiasMode mode)
    {
        var dense = new DenseLayer<double>(2, biasMode: mode);
        using var input = new Tensor<double>(new[] { 1, 3 });
        using var output = dense.Forward(input);
        dense.GetWeights().AsWritableSpan().Fill(9.0);
        if (dense.UseBias) dense.GetBiases().AsWritableSpan().Fill(3.0);

        using var bias = TensorParallelPartitioner<double>.DenseBias(dense, 2);
        Assert.Equal(mode == BiasMode.Never ? new[] { 0.0, 0.0 } : new[] { 3.0, 3.0 }, bias.ToArray());
    }
}
