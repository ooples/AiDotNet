using AiDotNet.Engines;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Tensors.Helpers;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TrainingMonitoring;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// The streaming loop reports step-level metrics to the configured training monitor every
/// <see cref="StreamingTrainingOptions{T, TInput, TOutput}.MonitorEveryNSteps"/> optimizer steps.
/// </summary>
public class StreamingStepMonitorTests
{
    private const int InDim = 4;
    private const int N = 40;
    private const int BatchSize = 4; // 10 batches (steps) per epoch

    private readonly ITestOutputHelper _output;

    public StreamingStepMonitorTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void DeferredLossFailure_DropsOnlyThatWindowAndResumesReporting()
    {
        var monitor = new RecordingMonitor();
        string session = monitor.StartSession("Deferred loss");
        using var reporter = new StreamingStepMonitorReporter<float>(monitor, session, 2, null, 0, null, 0);
        reporter.OnStep(1, true, 0, 4, 0.01, 4, 1, 1,
            deferredStepLoss: new Tensor<float>(new[] { 12f }, new[] { 1 }));
        // An invalid monitoring copy fails during the reduction, before the monitor receives any metric.
        reporter.OnStep(2, true, 0, 8, 0.01, 4, 1, 1,
            deferredStepLoss: new Tensor<float>(new[] { 2 }));
        reporter.OnStep(3, true, 3, 12, 0.01, 4, 1, 1);
        reporter.OnStep(4, true, 7, 16, 0.01, 4, 1, 1);
        monitor.EndSession(session);

        Assert.Equal(new[] { 4 }, monitor.Steps("train_loss"));
        Assert.Equal(new[] { 7.0 }, monitor.Values("train_loss"));
        Assert.Equal(new[] { 5.0 }, monitor.Values("train_loss_avg"));
    }

    internal static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader(int samples = N)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3);
        var x = new Tensor<float>[samples];
        var y = new Tensor<float>[samples];
        for (int i = 0; i < samples; i++)
        {
            var xi = new Tensor<float>(new[] { InDim });
            float target = 0.1f;
            for (int d = 0; d < InDim; d++)
            {
                float v = (float)(rng.NextDouble() * 2 - 1);
                xi[d] = v;
                target += 0.4f * v;
            }
            x[i] = xi;
            y[i] = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { target }));
        }

        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            samples, (i, _) => Task.FromResult((x[i], y[i])), BatchSize);
    }

    internal static (FeedForwardNeuralNetwork<float> Model, AdamOptimizer<float, Tensor<float>, Tensor<float>> Optimizer) TinyModel(
        int epochs, bool eager = false, bool clip = true, AdamAnomalyGuardMode anomalyGuard = AdamAnomalyGuardMode.Auto)
    {
        var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            AnomalyGuardMode = anomalyGuard,
            InitialLearningRate = 0.01,
            MaxIterations = epochs,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = clip,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>()
        };
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options);
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim, outputSize: 1, layers: layers);
        var networkOptions = new FeedForwardNeuralNetworkOptions { MaxGradNorm = clip ? 1.0 : 0.0 };
        var model = eager
            ? new EagerFeedForwardNetwork(arch, optimizer, networkOptions)
            : new FeedForwardNeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>(), options: networkOptions);
        return (model, optimizer);
    }

    /// <summary>A feed-forward network whose steps run on the eager tape path instead of a fused compiled plan.</summary>
    private sealed class EagerFeedForwardNetwork : FeedForwardNeuralNetwork<float>
    {
        public EagerFeedForwardNetwork(
            NeuralNetworkArchitecture<float> architecture,
            AdamOptimizer<float, Tensor<float>, Tensor<float>> optimizer,
            FeedForwardNeuralNetworkOptions options)
            : base(architecture, optimizer, new MeanSquaredErrorLoss<float>(), options)
        {
        }

        protected override bool FusedTrainingDisabledByConfiguration => true;
    }

    private static async Task<RecordingMonitor> Train(
        int epochs,
        long? maxSteps,
        int? monitorEvery,
        int? tokensPerSample = null,
        double resourceIntervalSeconds = 0,
        bool monitorGradNorm = false)
    {
        var (model, optimizer) = TinyModel(epochs);
        var monitor = new RecordingMonitor();
        var options = new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
        {
            Seed = 11,
            MaxSteps = maxSteps,
            TokensPerSample = tokensPerSample,
            MonitorResourceIntervalSeconds = resourceIntervalSeconds,
            MonitorGradNorm = monitorGradNorm,
        };
        if (monitorEvery is int every) options.MonitorEveryNSteps = every;

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), options)
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();
        return monitor;
    }

    [Fact(Timeout = 180000)]
    public async Task DefaultOptions_ReportEveryTenStepsAcrossEpochs_WithGlobalStepNumbers()
    {
        await Task.Yield();
        // 3 epochs x 10 steps = 30 global steps; reports at 10, 20, 30.
        var monitor = await Train(epochs: 3, maxSteps: null, monitorEvery: null);

        Assert.Equal(new[] { 10, 20, 30 }, monitor.Steps("train_loss"));
        Assert.Equal(new[] { 10, 20, 30 }, monitor.Steps("train_loss_avg"));
        Assert.Equal(new[] { 10, 20, 30 }, monitor.Steps("learning_rate"));
        Assert.Equal(new[] { 10, 20, 30 }, monitor.Steps("step_ms"));
        Assert.Equal(new[] { 10, 20, 30 }, monitor.Steps("samples_per_second"));
        Assert.Empty(monitor.Steps("tokens_per_second"));

        Assert.All(monitor.Values("train_loss"), v => Assert.True(v >= 0 && !double.IsNaN(v)));
        Assert.All(monitor.Values("learning_rate"), v => Assert.Equal(0.01, v, 6));
        Assert.All(monitor.Values("step_ms"), v => Assert.True(v > 0));
        Assert.All(monitor.Values("samples_per_second"), v => Assert.True(v > 0));

        // Progress: every report, plus the end of every epoch; total steps known from the loader (40 / 4 * 3).
        Assert.Contains(monitor.Progress, p => p.Step == 10 && p.TotalSteps == 30 && p.Epoch == 1 && p.TotalEpochs == 3);
        Assert.Contains(monitor.Progress, p => p.Step == 30 && p.TotalSteps == 30 && p.Epoch == 3);

        // End-of-epoch loss is still reported at the epoch number.
        Assert.Equal(3, monitor.Steps("loss").Length);
    }

    [Fact(Timeout = 180000)]
    public async Task MonitorEveryNSteps_IsHonoured_AndZeroDisablesStepReports()
    {
        await Task.Yield();
        var every4 = await Train(epochs: 100, maxSteps: 13, monitorEvery: 4);
        Assert.Equal(new[] { 4, 8, 12 }, every4.Steps("train_loss"));
        Assert.Equal(new[] { 4, 8, 12 }, every4.Steps("step_ms"));
        Assert.Contains(every4.Progress, p => p.Step == 12 && p.TotalSteps == 13);

        var off = await Train(epochs: 2, maxSteps: null, monitorEvery: 0);
        Assert.Empty(off.Steps("train_loss"));
        Assert.Empty(off.Steps("step_ms"));
        Assert.Equal(2, off.Steps("loss").Length);
    }

    [Fact(Timeout = 180000)]
    public async Task TokensPerSample_AddsTokenThroughput_ProportionalToSamples()
    {
        await Task.Yield();
        var monitor = await Train(epochs: 1, maxSteps: null, monitorEvery: 5, tokensPerSample: 128);
        var samples = monitor.Values("samples_per_second");
        var tokens = monitor.Values("tokens_per_second");
        Assert.Equal(new[] { 5, 10 }, monitor.Steps("samples_per_second"));
        Assert.Equal(new[] { 5, 10 }, monitor.Steps("tokens_per_second"));
        for (int i = 0; i < samples.Length; i++)
            Assert.Equal(samples[i] * 128, tokens[i], 3);
    }

    [Fact(Timeout = 180000)]
    public async Task ResourceUsage_IsReportedWhenTheIntervalElapses()
    {
        await Task.Yield();
        // A tiny interval elapses between every report.
        var monitor = await Train(epochs: 2, maxSteps: null, monitorEvery: 5, resourceIntervalSeconds: 1e-6);
        Assert.NotEmpty(monitor.Resources);
        Assert.All(monitor.Resources, r =>
        {
            Assert.True(r.MemoryMb > 0);
            Assert.True(r.CpuPercent >= 0);
            Assert.Null(r.GpuPercent);
        });
    }

    [Fact]
    public void ResourceInterval_PositiveIsNeverOff_ZeroIsOff_AndNonFiniteIsRejected()
    {
        // Zero (and anything not positive) is the off switch.
        Assert.Equal(0L, AiDotNet.TrainingMonitoring.StreamingStepMonitorReporter<float>.ResourceIntervalTicks(0));
        Assert.Equal(0L, AiDotNet.TrainingMonitoring.StreamingStepMonitorReporter<float>.ResourceIntervalTicks(-1));
        Assert.Equal(0L, AiDotNet.TrainingMonitoring.StreamingStepMonitorReporter<float>.ResourceIntervalTicks(double.NaN));
        // A positive interval below one tick is one tick, not off; one past the tick range saturates.
        Assert.Equal(1L, AiDotNet.TrainingMonitoring.StreamingStepMonitorReporter<float>.ResourceIntervalTicks(double.Epsilon));
        Assert.Equal(long.MaxValue, AiDotNet.TrainingMonitoring.StreamingStepMonitorReporter<float>.ResourceIntervalTicks(1e300));
        Assert.Equal(Stopwatch.Frequency * 2,
            AiDotNet.TrainingMonitoring.StreamingStepMonitorReporter<float>.ResourceIntervalTicks(2.0));

        foreach (double bad in new[] { double.PositiveInfinity, double.NegativeInfinity, double.NaN, -0.5 })
        {
            var options = new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { MonitorResourceIntervalSeconds = bad };
            var ex = Assert.Throws<ArgumentException>(() => options.Validate());
            Assert.Equal(nameof(options.MonitorResourceIntervalSeconds), ex.ParamName);
        }
        new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { MonitorResourceIntervalSeconds = 0 }.Validate();
    }

    [Fact(Timeout = 180000)]
    public async Task MonitorGradNorm_WithoutAnyClip_ReportsTheNormFromTheOptimizer()
    {
        await Task.Yield();
        // The anomaly guard is off, so it cannot supply the norm: what is reported comes from MonitorGradNorm's
        // reduction alone.
        var (model, optimizer) = TinyModel(epochs: 1, eager: true, clip: false, anomalyGuard: AdamAnomalyGuardMode.Never);
        var monitor = new RecordingMonitor();
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 11,
                MonitorEveryNSteps = 5,
                MonitorGradNorm = true,
                MonitorResourceIntervalSeconds = 0,
            })
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();

        Assert.Equal(new[] { 5, 10 }, monitor.Steps("grad_norm"));
        Assert.All(monitor.Values("grad_norm"), v => Assert.True(v > 0));
        Assert.False(optimizer.ComputeGradientNormEveryStep, "the opt-in reduction must be switched off after the run");
    }

    [Fact(Timeout = 180000)]
    public async Task WithoutAnyClipAndWithoutMonitorGradNorm_ReportsTheAnomalyGuardNorm_WithoutAnExtraReduction()
    {
        await Task.Yield();
        var (model, optimizer) = TinyModel(epochs: 1, eager: true, clip: false);
        var monitor = new RecordingMonitor();
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 11,
                MonitorEveryNSteps = 5,
                MonitorResourceIntervalSeconds = 0,
            })
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();

        Assert.Equal(new[] { 5, 10 }, monitor.Steps("train_loss"));
        // Adam's anomaly guard already reduces the global norm on every step, so the norm is still reported, at no
        // extra cost: the opt-in reduction stays off.
        Assert.Equal(new[] { 5, 10 }, monitor.Steps("grad_norm"));
        Assert.False(optimizer.ComputeGradientNormEveryStep);
    }

    [Fact(Timeout = 180000)]
    public async Task EagerStepWithTheDefaultClip_ReportsTheNormTheClipAlreadyComputed()
    {
        await Task.Yield();
        var (model, optimizer) = TinyModel(epochs: 2, eager: true, clip: true);
        var monitor = new RecordingMonitor();
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 11,
                MonitorResourceIntervalSeconds = 0,
            })
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();

        Assert.Equal(new[] { 10, 20 }, monitor.Steps("grad_norm"));
        Assert.All(monitor.Values("grad_norm"), v => Assert.True(v > 0 && !double.IsInfinity(v)));
        Assert.False(optimizer.ComputeGradientNormEveryStep, "the default path must not add a reduction");
    }

    [Fact(Timeout = 180000)]
    public async Task FusedCompiledStepWithTheDefaultClip_ReportsTheNormThePlansClipComputed()
    {
        await Task.Yield();
        // The fused compiled plan clips inside the plan; the reported norm is the one it computed for that clip (its
        // value against the gradients is tested in AiDotNet.Tensors), so no reduction is added.
        var (model, optimizer) = TinyModel(epochs: 2, eager: false, clip: true);
        var monitor = new RecordingMonitor();
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 11,
                MonitorGradNorm = true,
                MonitorResourceIntervalSeconds = 0,
            })
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();

        Assert.Equal(new[] { 10, 20 }, monitor.Steps("train_loss"));
        Assert.Equal(new[] { 10, 20 }, monitor.Steps("grad_norm"));
        Assert.All(monitor.Values("grad_norm"), v => Assert.True(v > 0 && !double.IsInfinity(v)));
        Assert.False(optimizer.ComputeGradientNormEveryStep, "the fused path must not add a reduction");
        // Every step ran in the fused plan: an eager fallback would run the optimizer's tape Step and clip there.
        Assert.Equal(0L, optimizer.TapeStepCount);
    }

    /// <summary>
    /// Wall time of a small streaming run with step reporting on (every 10 steps) and off, paired and interleaved.
    /// Prints the raw medians; asserts only that both arms trained.
    /// </summary>
    [Fact(Timeout = 600000)]
    [Trait("Category", "Benchmark")]
    public async Task Overhead_MonitorOnVersusOff_PairedInterleaved()
    {
        await Task.Yield();
        const int Repeats = 15;
        const int Steps = 1000;
        var on = new List<double>();
        var off = new List<double>();

        // Warm both arms once (JIT, first-step allocations).
        await TimedRun(10);
        await TimedRun(0);

        for (int r = 0; r < Repeats; r++)
        {
            // Alternate the order so neither arm always runs first.
            if (r % 2 == 0)
            {
                on.Add(await TimedRun(10));
                off.Add(await TimedRun(0));
            }
            else
            {
                off.Add(await TimedRun(0));
                on.Add(await TimedRun(10));
            }
        }

        double Median(List<double> xs)
        {
            var sorted = xs.OrderBy(v => v).ToArray();
            return sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
        }

        _output.WriteLine($"steps per run: {Steps}, repeats: {Repeats}");
        _output.WriteLine($"monitor on  (N=10) ms: {string.Join(", ", on.Select(v => v.ToString("F1")))}  median {Median(on):F1}");
        _output.WriteLine($"monitor off (N=0)  ms: {string.Join(", ", off.Select(v => v.ToString("F1")))}  median {Median(off):F1}");
        Assert.Equal(Repeats, on.Count);
        Assert.Equal(Repeats, off.Count);

        async Task<double> TimedRun(int every)
        {
            var (model, optimizer) = TinyModel(epochs: 1000);
            var monitor = new RecordingMonitor();
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = 11,
                    MaxSteps = Steps,
                    MonitorEveryNSteps = every,
                })
                .ConfigureTrainingMonitor(monitor);
            long start = Stopwatch.GetTimestamp();
            await builder.BuildAsync();
            long end = Stopwatch.GetTimestamp();

            // Each arm ran all of its steps and reported as configured, so the two timings compare like with like.
            const int StepsPerEpoch = N / BatchSize;
            Assert.NotEmpty(monitor.Progress);
            Assert.Equal(Steps / StepsPerEpoch, monitor.Progress[monitor.Progress.Count - 1].Epoch);
            if (every == 0)
            {
                Assert.Empty(monitor.Steps("train_loss"));
            }
            else
            {
                var reported = monitor.Steps("train_loss");
                Assert.Equal(Steps / every, reported.Length);
                Assert.Equal(Steps, reported[reported.Length - 1]);
                Assert.Contains(monitor.Progress, p => p.Step == Steps && p.TotalSteps == Steps);
            }
            return (end - start) * 1000.0 / Stopwatch.Frequency;
        }
    }

    internal sealed class RecordingMonitor : TrainingMonitor<float>
    {
        private readonly object _gate = new();
        private readonly List<(string Name, int Step, double Value)> _metrics = new();

        public List<(int Step, int TotalSteps, int Epoch, int TotalEpochs)> Progress { get; } = new();
        public List<(double CpuPercent, double MemoryMb, double? GpuPercent, double? GpuMemoryMb)> Resources { get; } = new();

        public override void LogMetric(string sessionId, string metricName, float value, int step, DateTime? timestamp = null)
        {
            lock (_gate) _metrics.Add((metricName, step, value));
            base.LogMetric(sessionId, metricName, value, step, timestamp);
        }

        public override void UpdateProgress(string sessionId, int currentStep, int totalSteps, int currentEpoch, int totalEpochs)
        {
            lock (_gate) Progress.Add((currentStep, totalSteps, currentEpoch, totalEpochs));
            base.UpdateProgress(sessionId, currentStep, totalSteps, currentEpoch, totalEpochs);
        }

        public override void LogResourceUsage(string sessionId, double cpuUsage, double memoryUsage, double? gpuUsage = null, double? gpuMemory = null)
        {
            lock (_gate) Resources.Add((cpuUsage, memoryUsage, gpuUsage, gpuMemory));
            base.LogResourceUsage(sessionId, cpuUsage, memoryUsage, gpuUsage, gpuMemory);
        }

        public int[] Steps(string name)
        {
            lock (_gate) return _metrics.Where(m => m.Name == name).Select(m => m.Step).ToArray();
        }

        public double[] Values(string name)
        {
            lock (_gate) return _metrics.Where(m => m.Name == name).Select(m => m.Value).ToArray();
        }
    }
}

/// <summary>Resource reports of a streaming run on a GPU engine. Sets the process-wide engine: runs apart.</summary>
[Collection("TrainingDiagnosticsSequential")]
public class StreamingStepMonitorGpuTests
{
    [SkippableFact(Timeout = 300000)]
    public async Task ResourceUsage_OnAGpuEngine_ReportsTheDevicesUsedMemoryInMegabytes()
    {
        await Task.Yield();
        using var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        Skip.If(!gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");
        Skip.IfNot(AiDotNet.Tensors.Engines.DevicePrimitives.GpuMemoryStats.TryGetDeviceMemory(gpu.GetBackend()!, out _, out _),
            "This backend's driver reports no device memory.");
        var previous = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        // The test assembly sets AIDOTNET_DISABLE_GPU, under which BuildAsync puts the process on the CPU engine. This
        // collection runs alone, so the opt-out is lifted for the run and the caller-assigned engine is kept.
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        try
        {
            var (model, optimizer) = StreamingStepMonitorTests.TinyModel(epochs: 2);
            var monitor = new StreamingStepMonitorTests.RecordingMonitor();
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(StreamingStepMonitorTests.Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = 11,
                    MonitorEveryNSteps = 5,
                    MonitorResourceIntervalSeconds = 1e-6,
                })
                .ConfigureTrainingMonitor(monitor)
                .BuildAsync();

            // Every report carries the device's used memory (MB), and the run was not stopped as "critical" by it:
            // read as a percentage, any value above 95 MB was.
            Assert.Equal(new[] { 5, 10, 15, 20 }, monitor.Steps("train_loss"));
            var used = monitor.Values("gpu_device_memory_used_mb");
            Assert.NotEmpty(used);
            Assert.Equal(used.Length, monitor.Resources.Count);
            for (int i = 0; i < used.Length; i++)
            {
                Assert.True(monitor.Resources[i].GpuMemoryMb is double mb && mb > 0, $"report {i} has no GPU memory");
                Assert.Equal(used[i], monitor.Resources[i].GpuMemoryMb!.Value, 0.5);
            }
            // And it is the figure nvidia-smi prints for the device. Other processes can allocate between the reads:
            // 256 MiB of slack, well below the 1.2-1.5 GB the driver's total - free was off under WDDM.
            if (gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend { DeviceUuidForTests: { } uuid }
                && NvidiaSmiUsedMb(uuid) is double smiMb)
                Assert.True(Math.Abs(used[^1] - smiMb) <= 256,
                    $"reported {used[^1]:F1} MB of device memory in use; nvidia-smi {smiMb} MiB");
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = previous;
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
        }
    }

    // nvidia-smi's memory.used (MiB) for the device with this UUID, or null where nvidia-smi is not on PATH. A probe
    // that hangs (a wedged driver) is killed and fails the comparison instead of holding the test to its timeout.
    private static double? NvidiaSmiUsedMb(string uuid)
    {
        const int ProbeTimeoutMs = 30_000;
        var info = new System.Diagnostics.ProcessStartInfo("nvidia-smi",
            $"-i {uuid} --query-gpu=memory.used --format=csv,noheader,nounits")
        { RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true };
        System.Diagnostics.Process smi;
        try
        {
            smi = System.Diagnostics.Process.Start(info)!;
        }
        catch (System.ComponentModel.Win32Exception) { return null; }

        using (smi)
        {
            // Read stdout concurrently, so a full pipe cannot block the child's exit, and bound the wait for both.
            var stdout = smi.StandardOutput.ReadToEndAsync();
            if (!smi.WaitForExit(ProbeTimeoutMs) || !stdout.Wait(ProbeTimeoutMs))
            {
                try { smi.Kill(); }
                catch (InvalidOperationException) { /* it exited between the wait and the kill */ }
                Assert.Fail($"nvidia-smi did not finish within {ProbeTimeoutMs} ms; the comparison could not run.");
            }
            string line = stdout.Result.Trim();
            return smi.ExitCode == 0 && double.TryParse(line, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double mb) ? mb : null;
        }
    }
}

/// <summary>
/// A learning-rate scheduler that steps per epoch must advance during streaming training of a neural network
/// (<c>ConfigureDataLoader</c> with a streaming loader), as it does in the in-memory path.
/// </summary>
public class StreamingEpochSchedulerTests
{
    private const int InputDim = 4, OutputDim = 2, Samples = 16, BatchSize = 4;

    private static FeedForwardNeuralNetwork<float> CreateMlp()
    {
        var rng = RandomHelper.CreateSeededRandom(31);
        var layers = new List<ILayer<float>>
        {
            SeededDense(InputDim, 6, new TanhActivation<float>(), rng),
            SeededDense(6, OutputDim, new IdentityActivation<float>(), rng),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: layers);
        return new FeedForwardNeuralNetwork<float>(
            arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions());
    }

    private static DenseLayer<float> SeededDense(int inputSize, int outputSize, IActivationFunction<float> activation, Random rng)
    {
        var layer = new DenseLayer<float>(outputSize, activation, AiDotNet.Initialization.InitializationStrategies<float>.Eager);
        _ = layer.Forward(new Tensor<float>(new[] { 1, inputSize }));
        var p = layer.GetParameters();
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);
        layer.SetParameters(p);
        return layer;
    }

    private static (Tensor<float>[] X, Tensor<float>[] Y) CreateDataset()
    {
        var rng = RandomHelper.CreateSeededRandom(32);
        var xs = new Tensor<float>[Samples];
        var ys = new Tensor<float>[Samples];
        for (int i = 0; i < Samples; i++)
        {
            xs[i] = new Tensor<float>(new[] { InputDim });
            ys[i] = new Tensor<float>(new[] { OutputDim });
            for (int d = 0; d < InputDim; d++) xs[i][d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int o = 0; o < OutputDim; o++) ys[i][o] = (float)Math.Sin(xs[i][o] + xs[i][o + 1]);
        }
        return (xs, ys);
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> CreateAdam(int epochs) =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
        });

    private static async Task<Vector<float>> TrainStreaming(int epochs, ILearningRateScheduler scheduler, Action<AdamOptimizer<float, Tensor<float>, Tensor<float>>>? inspect = null)
    {
        var (xs, ys) = CreateDataset();
        using var model = CreateMlp();
        var optimizer = CreateAdam(epochs);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureLearningRateScheduler(scheduler)
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7 })
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu })
            .BuildAsync();
        inspect?.Invoke(optimizer);
        return model.GetParameters();
    }

    [Fact(Timeout = 120000)]
    public async Task PerEpochScheduler_AdvancesOncePerStreamedEpoch()
    {
        double rate = double.NaN;
        await TrainStreaming(3, new StepLRScheduler(0.01, stepSize: 1, gamma: 0.5), o => rate = o.GetCurrentLearningRate());

        // Three epochs end three times: 0.01 * 0.5^3. Before the fix a network's streamed epochs never reached the
        // scheduler and the rate stayed at 0.01.
        Assert.Equal(0.01 * 0.125, rate, 12);
    }

    [Fact(Timeout = 120000)]
    public async Task PerEpochScheduler_RateReachesTheUpdate()
    {
        // Epoch 0 trains at 0.01; every later epoch at 0. If the stepped rate reaches the update, three epochs end
        // at the weights one epoch reaches.
        static double Schedule(int epoch) => epoch == 0 ? 1.0 : 0.0;
        var oneEpoch = await TrainStreaming(1, new LambdaLRScheduler(0.01, Schedule));
        var threeEpochs = await TrainStreaming(3, new LambdaLRScheduler(0.01, Schedule));

        var initial = CreateMlp().GetParameters();
        double moved = 0, diff = 0;
        for (int i = 0; i < initial.Length; i++)
        {
            moved = Math.Max(moved, Math.Abs(oneEpoch[i] - initial[i]));
            diff = Math.Max(diff, Math.Abs(threeEpochs[i] - oneEpoch[i]));
        }

        Assert.True(moved > 1e-4, $"The first epoch did not train (max change {moved:G4}).");
        Assert.True(diff == 0.0, $"Epochs scheduled at rate 0 still moved the weights by up to {diff:G4}.");
    }
}
