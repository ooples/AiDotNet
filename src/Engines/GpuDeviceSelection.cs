using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Engines;

/// <summary>Selects an engine for one build without changing the process engine or backend order.</summary>
internal static class GpuDeviceSelection
{
    internal static ModelEngineLease Acquire(GpuAccelerationConfig? config, GpuExecutionOptions? options = null)
    {
        if (config is { DeviceIndex: < 0 })
            throw new ArgumentOutOfRangeException(nameof(config), config.DeviceIndex, "GpuAccelerationConfig.DeviceIndex cannot be negative.");

        // Current would complete a pending process-wide probe, even for a CPU-only or explicitly indexed build.
        IEngine ambient = AiDotNetEngine.PeekCurrent();
        if (config is null)
        {
            if (EngineOptions.DisableGpu) return Cpu(ambient);
            // A nested default build can outlive the result whose scope it inherited.
            if (ModelEngineLease.Current is { } active && ReferenceEquals(active.Engine, ambient))
                return active.Retain();
            if (!AiDotNetEngine.IsGpuAutoDetectionDeferred || AiDotNetEngine.IsCallerAssigned || ambient.SupportsGpu)
                return ModelEngineLease.Create(ambient, ownsEngine: false);
            config = new GpuAccelerationConfig();
        }

        if (config.UsageLevel == GpuUsageLevel.AlwaysCpu || config.DeviceType == GpuDeviceType.CPU)
            return Cpu(ambient);

        bool needsGpu = config.UsageLevel switch
        {
            GpuUsageLevel.AlwaysGpu or GpuUsageLevel.Aggressive => true,
            GpuUsageLevel.Default or GpuUsageLevel.Conservative => false,
            _ => throw new ArgumentException($"Unknown GPU usage level: {config.UsageLevel}", nameof(config))
        };
        var required = GpuBackendOptions.RequiredBackend;
        var backend = config.DeviceType switch
        {
            GpuDeviceType.Auto => required,
            GpuDeviceType.CUDA => GpuBackendType.Cuda,
            GpuDeviceType.OpenCL => GpuBackendType.OpenCl,
            _ => throw new ArgumentException($"Unknown GPU device type: {config.DeviceType}", nameof(config))
        };
        if (required != GpuBackendType.None && backend != required)
            throw new InvalidOperationException($"The requested GPU backend {backend} conflicts with the required backend {required}.");

        if (EngineOptions.DisableGpu || AiDotNetEngine.GpuCircuitBroken)
        {
            if (needsGpu || required != GpuBackendType.None)
                throw new InvalidOperationException($"GPU acceleration ({config.UsageLevel}) is required but GPU execution is disabled or faulted.");
            return Cpu(ambient);
        }

        int index = config.DeviceIndex;
        if (index != 0 && backend is not (GpuBackendType.None or GpuBackendType.Cuda))
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] DeviceIndex {index} selects a CUDA device. {backend} uses its default device.");
            index = 0;
        }

        if (index != 0)
        {
            try
            {
                return Open(GpuBackendType.Cuda, index, options);
            }
            catch (Exception ex) when (CanFallBack(ex))
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"[AiDotNet] CUDA device {index} is unavailable ({ex.Message}). Trying the first available device.");
            }
        }

        try
        {
            return Open(backend, 0, options);
        }
        catch (Exception ex) when (CanFallBack(ex))
        {
            if (needsGpu || required != GpuBackendType.None)
                throw new InvalidOperationException(
                    $"GPU acceleration ({config.UsageLevel}) requires a working GPU. {ex.Message}", ex);
            System.Diagnostics.Trace.TraceWarning($"[AiDotNet] GPU initialization failed ({ex.Message}). Using the CPU for this model.");
            return Cpu(ambient);
        }
    }

    private static ModelEngineLease Cpu(IEngine ambient)
        => ambient.GetType() == typeof(CpuEngine)
            ? ModelEngineLease.Create(ambient, ownsEngine: false)
            : ModelEngineLease.Create(new CpuEngine(), ownsEngine: true);

    private static bool CanFallBack(Exception error)
        => error is not (OutOfMemoryException or OperationCanceledException) && !GpuBackendOptions.IsConfigurationError(error);

    private static ModelEngineLease Open(GpuBackendType backend, int index, GpuExecutionOptions? options)
    {
        var device = backend is GpuBackendType.Cuda or GpuBackendType.OpenCl ? OpenDevice(backend, index) : null;
        DirectGpuTensorEngine? engine = null;
        try
        {
            engine = device is null ? new DirectGpuTensorEngine() : new DirectGpuTensorEngine(device);
            if (!engine.SupportsGpu)
                throw new InvalidOperationException("No compatible GPU was detected.");

            // Match the correctness check in Tensors' process-wide detection before accepting the device.
            using (AiDotNetEngine.UseInCurrentContext(engine))
            using (GpuLaunchProbe.DetectionScope())
            using (TensorScope.Begin())
            {
                var a = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 2, 2 });
                var b = new Tensor<float>(new float[] { 5, 6, 7, 8 }, new[] { 2, 2 });
                var actual = ((IEngine)engine).TensorMatMul(a, b).ToArray();
                if (!actual.SequenceEqual(new float[] { 19, 22, 43, 50 }) || AiDotNetEngine.GpuCircuitBroken)
                    throw new InvalidOperationException("GPU matrix multiplication failed its correctness check.");
            }

            return CreateLease(engine, device, options);
        }
        catch
        {
            engine?.Dispose();
            throw;
        }
    }

    // An engine that detected its own device moves the results callers still hold to the host when it closes. One on a
    // supplied device doesn't: it relies on that device staying open. So a selected device is opened once and stays
    // open for the process, and every model on it gets its own engine. A prediction can then still be read after its
    // result was disposed, with no copy per call, and a second model on the device opens no second connection.
    private static readonly Dictionary<(GpuBackendType Backend, int Index), DirectGpuEngine> OpenDevices = new();

    private static DirectGpuEngine OpenDevice(GpuBackendType backend, int index)
    {
        lock (OpenDevices)
        {
            if (OpenDevices.TryGetValue((backend, index), out var open) && open.Backend is { IsAvailable: true }) return open;

            var device = new DirectGpuEngine(backend == GpuBackendType.Cuda ? new CudaBackend(index) : new OpenClBackend());
            if (!device.IsAvailable)
            {
                string reason = (device.Backend as CudaBackend)?.InitializationError ?? "No compatible GPU was detected.";
                device.Dispose();
                throw new InvalidOperationException(reason);
            }

            OpenDevices[(backend, index)] = device;
            return device;
        }
    }

    /// <summary>
    /// Creates the lease for an engine. On a shared <paramref name="device"/>, the last release closes the engine and
    /// frees the device memory nothing uses; the device itself stays open.
    /// </summary>
    internal static ModelEngineLease CreateLease(DirectGpuTensorEngine engine, DirectGpuEngine? device, GpuExecutionOptions? options)
        => ModelEngineLease.Create(engine, ownsEngine: true,
            ownedBackend: device is null ? null : new IdleDeviceMemory(device), options: options);

    private sealed class IdleDeviceMemory : IDisposable
    {
        private readonly DirectGpuEngine _device;
        internal IdleDeviceMemory(DirectGpuEngine device) => _device = device;

        public void Dispose()
        {
            if (!AiDotNetEngine.GpuCircuitBroken && _device.Backend is { IsAvailable: true } and IDeviceMemoryPressure memory)
                memory.ReleaseCachedBuffers();
        }
    }

    /// <summary>The CUDA device selected in the calling execution context, if any.</summary>
    internal static int? CurrentCudaDeviceOrdinal()
        => AiDotNetEngine.Current is DirectGpuTensorEngine engine
            && engine.GetBackend() is CudaBackend cuda && cuda.IsAvailable
                ? cuda.DeviceOrdinal
                : null;
}
