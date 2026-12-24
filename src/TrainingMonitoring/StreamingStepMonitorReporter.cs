using System.Diagnostics;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using LogLevel = AiDotNet.Interfaces.LogLevel;

namespace AiDotNet.TrainingMonitoring;

/// <summary>
/// Reports step-level metrics and periodic resource usage from the streaming training loop to an
/// <see cref="ITrainingMonitor{T}"/>.
/// </summary>
/// <remarks>
/// Every <c>everyNSteps</c> optimizer steps it logs, at the global step: <c>train_loss</c>, <c>train_loss_avg</c>,
/// <c>learning_rate</c>, <c>step_ms</c>, <c>samples_per_second</c>, <c>tokens_per_second</c> (when tokens per sample
/// is known) and <c>grad_norm</c> (when the optimizer step computed one), then calls
/// <see cref="ITrainingMonitor{T}.UpdateProgress"/>. Times are raw <see cref="Stopwatch"/> readings over the window
/// since the previous report. Deferred losses stay on the device until a report is due. A failed report
/// discards that window and leaves the training and checkpoint paths free to continue.
/// </remarks>
/// <typeparam name="T">The numeric type of the monitor's metric values.</typeparam>
internal sealed class StreamingStepMonitorReporter<T> : IDisposable
{
    private const double BytesPerMegabyte = 1024.0 * 1024.0;

    private readonly ITrainingMonitor<T> _monitor;
    private readonly string _sessionId;
    private readonly int _everyNSteps;
    private readonly int? _tokensPerSample;
    private readonly long _resourceIntervalTicks;
    private readonly Func<double?>? _gradNormSource;
    private readonly Func<System.Collections.Generic.Dictionary<string, T>>? _extraIntervalMetricsSource;
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private long _windowStartTimestamp;
    private long _windowStartSamples;
    private double _windowLossSum;
    private long _windowLossCount;

    // Step losses still on the device (a compiled step's loss, copied so the next step cannot overwrite it), with the
    // update count each stands for. Read when the window reports: reading each step's loss as it ran made the host wait
    // for the device on every step, so it could not prepare the next step while the device ran this one.
    // The update-weighted mean of the window's deferred step losses, kept as a running mean so no narrow-type sum is
    // formed: two finite float losses near float.MaxValue have a finite mean but an infinite float sum. Widened to double
    // (times the count) when the window reports.
    private Tensor<T>? _windowDeferredLossMean;
    private long _windowDeferredCount;           // updates the running mean covers
    private Tensor<T>? _lastDeferredLoss;        // the latest deferred step's loss
    private bool _disposed;
    // Optimizer updates since the last report: step_ms is per update, and a step trained one sample at a time is several.
    private long _windowUpdates;
    // The global step of the previous OnStep: a step that advanced several global steps (a distillation batch whose
    // sub-batches are each an optimizer step) reports when it passed a multiple of the interval.
    private long _lastGlobalStep;

    private long _lastResourceTimestamp;
    private TimeSpan _lastProcessorTime;
    private bool _resourceBaselineTaken;

    /// <summary>Creates a reporter for one monitor session.</summary>
    /// <param name="monitor">The monitor to report to.</param>
    /// <param name="sessionId">The monitor session the loop opened.</param>
    /// <param name="everyNSteps">Reporting interval in optimizer steps; must be positive.</param>
    /// <param name="tokensPerSample">Tokens per sample for <c>tokens_per_second</c>, or null.</param>
    /// <param name="resourceIntervalSeconds">Resource sampling interval in seconds; 0 disables it.</param>
    /// <param name="gradNormSource">Returns the last step's gradient norm, or null when none was computed.</param>
    /// <param name="startStep">The global step training resumes from.</param>
    /// <param name="totalSteps">The planned step count, or 0 when unknown.</param>
    public StreamingStepMonitorReporter(
        ITrainingMonitor<T> monitor,
        string sessionId,
        int everyNSteps,
        int? tokensPerSample,
        double resourceIntervalSeconds,
        Func<double?>? gradNormSource,
        long startStep,
        long totalSteps = 0,
        Func<System.Collections.Generic.Dictionary<string, T>>? extraIntervalMetricsSource = null)
    {
        TotalSteps = totalSteps;
        _lastGlobalStep = startStep;
        _monitor = monitor ?? throw new ArgumentNullException(nameof(monitor));
        _sessionId = sessionId ?? throw new ArgumentNullException(nameof(sessionId));
        if (everyNSteps <= 0) throw new ArgumentOutOfRangeException(nameof(everyNSteps));
        _everyNSteps = everyNSteps;
        _tokensPerSample = tokensPerSample;
        _resourceIntervalTicks = ResourceIntervalTicks(resourceIntervalSeconds);
        _gradNormSource = gradNormSource;
        _extraIntervalMetricsSource = extraIntervalMetricsSource;
        _windowStartTimestamp = Stopwatch.GetTimestamp();
        _lastResourceTimestamp = _windowStartTimestamp;
    }

    /// <summary>
    /// The resource interval in stopwatch ticks: 0 (off) only for zero, negative or NaN seconds. A positive interval
    /// shorter than one tick is one tick, so it never reads as off, and one beyond the tick range saturates.
    /// </summary>
    internal static long ResourceIntervalTicks(double resourceIntervalSeconds)
    {
        if (!(resourceIntervalSeconds > 0)) return 0L;
        double ticks = resourceIntervalSeconds * Stopwatch.Frequency;
        if (ticks >= long.MaxValue) return long.MaxValue;
        return Math.Max(1L, (long)ticks);
    }

    /// <summary>The planned step count passed to <see cref="ITrainingMonitor{T}.UpdateProgress"/>, or 0 when unknown.</summary>
    public long TotalSteps { get; }

    /// <summary>
    /// Records one completed optimizer step and reports when the step is a multiple of the interval.
    /// </summary>
    /// <param name="globalStep">The global step just completed (1-based, counted across epochs).</param>
    /// <param name="hasLoss">False when the step produced no loss (a distributed rank with no local samples).</param>
    /// <param name="stepLoss">The step's loss as already read to the host; ignored when <paramref name="hasLoss"/> is false.</param>
    /// <param name="totalSamplesSeen">Samples consumed by training so far (cumulative).</param>
    /// <param name="learningRate">The optimizer's current learning rate.</param>
    /// <param name="totalSteps">The planned step count, or 0 when unknown.</param>
    /// <param name="currentEpoch">The current epoch (1-based).</param>
    /// <param name="totalEpochs">The planned epoch count.</param>
    /// <param name="optimizerUpdates">The optimizer updates this step applied: 1 for a stacked batch or an accumulated
    /// update; more when a batch that could not be stacked was trained one sample at a time. <c>step_ms</c> and
    /// <c>train_loss_avg</c> are in update units, so <paramref name="stepLoss"/> is then the mean of those updates' losses
    /// and counts once per update.</param>
    /// <param name="deferredStepLoss">The step's loss as an owned one-element tensor not yet read from the device, or
    /// <c>null</c> when <paramref name="stepLoss"/> holds it. Read only when this step reports; the reporter disposes it.</param>
    public void OnStep(
        long globalStep,
        bool hasLoss,
        T stepLoss,
        long totalSamplesSeen,
        double learningRate,
        long totalSteps,
        int currentEpoch,
        int totalEpochs,
        int optimizerUpdates = 1,
        Tensor<T>? deferredStepLoss = null)
    {
        if (optimizerUpdates <= 0) throw new ArgumentOutOfRangeException(nameof(optimizerUpdates));
        long previousStep = _lastGlobalStep;
        _lastGlobalStep = globalStep;
        try
        {
            _windowUpdates += optimizerUpdates;
            if (!hasLoss)
            {
                ReleaseLoss(deferredStepLoss);
            }
            else
            {
                if (deferredStepLoss is not null)
                    AddDeferredLoss(deferredStepLoss, optimizerUpdates);
                else
                    _windowLossSum += _numOps.ToDouble(stepLoss) * optimizerUpdates;
                _windowLossCount += optimizerUpdates;
            }

            if (globalStep / _everyNSteps == previousStep / _everyNSteps)
                return;

            // The window reports: its device-held losses are read now, once per report rather than once per step.
            // Ownership is cleared before the read, and the tensors released whether or not the read succeeds.
            if (_windowDeferredLossMean is { } deferredMean)
            {
                _windowDeferredLossMean = null;
                long deferredCount = _windowDeferredCount;
                _windowDeferredCount = 0;
                try
                {
                    _windowLossSum += _numOps.ToDouble(deferredMean.GetFlat(0)) * deferredCount;
                }
                finally
                {
                    deferredMean.Dispose();
                }
            }

            if (_lastDeferredLoss is { } lastDeferred)
            {
                _lastDeferredLoss = null;
                try
                {
                    if (ReferenceEquals(lastDeferred, deferredStepLoss)) stepLoss = lastDeferred.GetFlat(0);
                }
                finally
                {
                    lastDeferred.Dispose();
                }
            }

            long now = Stopwatch.GetTimestamp();
            long updates = _windowUpdates;
            double seconds = (now - _windowStartTimestamp) / (double)Stopwatch.Frequency;
            long samples = totalSamplesSeen - _windowStartSamples;
            int step = ClampToInt(globalStep);

            if (hasLoss)
                _monitor.LogMetric(_sessionId, "train_loss", stepLoss, step);
            if (_windowLossCount > 0)
                _monitor.LogMetric(_sessionId, "train_loss_avg", _numOps.FromDouble(_windowLossSum / _windowLossCount), step);
            if (!double.IsNaN(learningRate))
                _monitor.LogMetric(_sessionId, "learning_rate", _numOps.FromDouble(learningRate), step);
            if (updates > 0 && seconds > 0)
            {
                _monitor.LogMetric(_sessionId, "step_ms", _numOps.FromDouble(seconds * 1000.0 / updates), step);
                _monitor.LogMetric(_sessionId, "samples_per_second", _numOps.FromDouble(samples / seconds), step);
                if (_tokensPerSample is int tokens)
                    _monitor.LogMetric(_sessionId, "tokens_per_second", _numOps.FromDouble(samples * (double)tokens / seconds), step);
            }

            if (_gradNormSource?.Invoke() is double gradNorm)
            {
                if (!double.IsNaN(gradNorm) && !double.IsInfinity(gradNorm))
                {
                    _monitor.LogMetric(_sessionId, "grad_norm", _numOps.FromDouble(gradNorm), step);
                }
                else
                {
                    // A non-finite norm is usually a step the optimizer's anomaly guard (or loss scaling) skipped.
                    // As a metric it would read as a training failure to monitors that stop on non-finite values,
                    // so it is reported as a warning instead.
                    _monitor.LogMessage(_sessionId, LogLevel.Warning,
                        $"Non-finite gradient norm ({gradNorm}) at step {globalStep}.");
                }
            }

            if (_extraIntervalMetricsSource?.Invoke() is { Count: > 0 } extraMetrics)
            {
                foreach (var metric in extraMetrics)
                    _monitor.LogMetric(_sessionId, "train_" + metric.Key, metric.Value, step);
            }

            _monitor.UpdateProgress(_sessionId, step, ClampToInt(totalSteps), currentEpoch, totalEpochs);

            if (_resourceIntervalTicks > 0 && (!_resourceBaselineTaken || now - _lastResourceTimestamp >= _resourceIntervalTicks))
                ReportResourceUsage(now, step);
        }
        catch (Exception ex)
        {
            // Drop a failed reporting window without delaying training or its checkpoint.
            ReleaseDeferredLosses();
            Trace.TraceWarning($"Training monitor step report failed at step {globalStep}: {ex}");
        }

        _windowStartTimestamp = Stopwatch.GetTimestamp();
        _windowStartSamples = totalSamplesSeen;
        _windowLossSum = 0.0;
        _windowLossCount = 0;
        _windowUpdates = 0;
    }

    // Adds a deferred step loss to the window on the device: one small kernel, no read.
    private void AddDeferredLoss(Tensor<T> loss, int optimizerUpdates)
    {
        // Take ownership before any device work so the caller's failure path can release both tensors.
        ReleaseLoss(_lastDeferredLoss);
        _lastDeferredLoss = loss;
        if (loss.Length != 1)
            throw new ArgumentException("A deferred step loss must contain exactly one value.", nameof(loss));

        using var noScope = AiDotNet.Tensors.Engines.TensorScope.Suspend();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        long count = _windowDeferredCount + optimizerUpdates;
        if (_windowDeferredLossMean is { } mean)
        {
            // Update the mean without forming the potentially overflowing sum.
            using var diff = engine.TensorSubtract(loss, mean);
            using var scaled = engine.TensorMultiplyScalar(diff, _numOps.FromDouble(optimizerUpdates / (double)count));
            _windowDeferredLossMean = engine.TensorAdd(mean, scaled);
            ReleaseLoss(mean);
        }
        else
        {
            _windowDeferredLossMean = engine.TensorAddScalar(loss, _numOps.Zero);
        }
        _windowDeferredCount = count;
    }

    private static void ReleaseLoss(Tensor<T>? loss)
    {
        try
        {
            loss?.Dispose();
        }
        catch (Exception ex)
        {
            Trace.TraceWarning($"Training monitor could not release a deferred loss: {ex}");
        }
    }

    private void ReleaseDeferredLosses()
    {
        ReleaseLoss(_windowDeferredLossMean);
        _windowDeferredLossMean = null;
        _windowDeferredCount = 0;
        ReleaseLoss(_lastDeferredLoss);
        _lastDeferredLoss = null;
    }

    /// <summary>
    /// Releases the device losses of a window that has not reported (training ended between reports, or a callback
    /// threw). Epoch ends do not call this: a window can span epochs.
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseDeferredLosses();
    }

    /// <summary>
    /// Reports progress at the end of an epoch, so a monitor's stall detection sees the latest step even when the
    /// epoch ended between reporting steps.
    /// </summary>
    public void OnEpochEnd(long globalStep, int currentEpoch, int totalEpochs)
    {
        try
        {
            _monitor.UpdateProgress(_sessionId, ClampToInt(globalStep), ClampToInt(TotalSteps), currentEpoch, totalEpochs);
        }
        catch (Exception ex)
        {
            Trace.TraceWarning($"Training monitor progress report failed at step {globalStep}: {ex}");
        }
    }

    private void ReportResourceUsage(long now, int step)
    {
        // TotalProcessorTime is one GetProcessTimes call. Environment.WorkingSet reads this process's counters only;
        // Process.WorkingSet64 snapshots every process on the machine (Windows), which costs milliseconds.
        TimeSpan cpuTime;
        using (var process = Process.GetCurrentProcess())
            cpuTime = process.TotalProcessorTime;
        double workingSetMb = Environment.WorkingSet / BytesPerMegabyte;

        if (!_resourceBaselineTaken)
        {
            // The first sample only fixes the CPU-time baseline (a percentage needs a delta). Take it at the start
            // of the run so the first report covers a full interval.
            _resourceBaselineTaken = true;
            _lastProcessorTime = cpuTime;
            _lastResourceTimestamp = now;
            return;
        }

        double wallSeconds = (now - _lastResourceTimestamp) / (double)Stopwatch.Frequency;
        double cpuPercent = wallSeconds > 0
            ? (cpuTime - _lastProcessorTime).TotalSeconds / wallSeconds / Environment.ProcessorCount * 100.0
            : 0.0;
        _lastProcessorTime = cpuTime;
        _lastResourceTimestamp = now;

        var gpu = TryReadGpuMemory();
        // gpuMemory is the device's used memory in MB (the ITrainingMonitor contract; what nvidia-smi shows, every
        // process on the device included). gpuUsage is the device's utilization percentage.
        _monitor.LogResourceUsage(_sessionId, cpuPercent, workingSetMb, gpuUsage: gpu?.UtilizationPercent,
            gpuMemory: gpu?.DeviceUsedMb);
        if (gpu is { } g)
        {
            _monitor.LogMetric(_sessionId, "gpu_memory_allocated_mb", _numOps.FromDouble(g.AllocatedMb), step);
            _monitor.LogMetric(_sessionId, "gpu_memory_reserved_mb", _numOps.FromDouble(g.ReservedMb), step);
            if (g.TotalMb > 0)
                _monitor.LogMetric(_sessionId, "gpu_memory_total_mb", _numOps.FromDouble(g.TotalMb), step);
            if (g.DeviceUsedMb is double deviceUsed)
                _monitor.LogMetric(_sessionId, "gpu_device_memory_used_mb", _numOps.FromDouble(deviceUsed), step);
            if (g.UtilizationPercent is double utilization)
                _monitor.LogMetric(_sessionId, "gpu_utilization_percent", _numOps.FromDouble(utilization), step);
            if (g.MemoryUtilizationPercent is double memoryUtilization)
                _monitor.LogMetric(_sessionId, "gpu_memory_utilization_percent", _numOps.FromDouble(memoryUtilization), step);
        }
    }

    /// <summary>
    /// Takes the resource baseline now (at the start of the run), so the first resource report after one interval
    /// has a CPU-time delta to report.
    /// </summary>
    public void TakeResourceBaseline()
    {
        if (_resourceIntervalTicks <= 0 || _resourceBaselineTaken) return;
        try
        {
            ReportResourceUsage(Stopwatch.GetTimestamp(), 0);
        }
        catch (Exception ex)
        {
            Trace.TraceWarning($"Training monitor resource baseline failed: {ex}");
        }
    }

    // The GPU allocator's own accounting (GpuMemoryStats) for the active GPU engine's backend; the device's memory in
    // use by every process (as nvidia-smi reports it, through NVML on CUDA; else total minus free) and its total; and the device's kernel and
    // memory-traffic utilization over the driver's last sample period (NVML on CUDA). The device-wide figures are
    // null where the backend's driver does not report them.
    private static (double AllocatedMb, double ReservedMb, double TotalMb, double? DeviceUsedMb, double? UtilizationPercent,
        double? MemoryUtilizationPercent)? TryReadGpuMemory()
    {
        if (AiDotNetEngine.Current is not DirectGpuTensorEngine gpuEngine)
            return null;
        var backend = gpuEngine.GetBackend();
        if (backend is null)
            return null;
        var snapshot = GpuMemoryStats.Snapshot(backend);
        double totalMb = backend.GlobalMemoryBytes / BytesPerMegabyte;
        double? deviceUsedMb = null;
        // The management library's figure first (NVML on CUDA: nvidia-smi's memory.used). The driver's total - free
        // is the fallback only: under Windows' display driver model it answers this process's budget, over a GB off.
        if (GpuUtilization.TryReadDeviceMemory(backend, out long usedBytes, out long nvmlTotalBytes))
        {
            deviceUsedMb = usedBytes / BytesPerMegabyte;
            totalMb = nvmlTotalBytes / BytesPerMegabyte;
        }
        else if (GpuMemoryStats.TryGetDeviceMemory(backend, out long freeBytes, out long totalBytes))
        {
            deviceUsedMb = (totalBytes - freeBytes) / BytesPerMegabyte;
            totalMb = totalBytes / BytesPerMegabyte;
        }
        double? utilization = null, memoryUtilization = null;
        if (GpuUtilization.TryRead(backend, out int gpuPercent, out int memoryPercent))
        {
            utilization = gpuPercent;
            memoryUtilization = memoryPercent;
        }
        return (snapshot.AllocatedBytes / BytesPerMegabyte, snapshot.ReservedBytes / BytesPerMegabyte, totalMb,
            deviceUsedMb, utilization, memoryUtilization);
    }

    private static int ClampToInt(long value) =>
        value > int.MaxValue ? int.MaxValue : value < 0 ? 0 : (int)value;
}
