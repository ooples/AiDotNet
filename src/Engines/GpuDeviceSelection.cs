using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;

namespace AiDotNet.Engines;

/// <summary>
/// Applies <see cref="GpuAccelerationConfig.DeviceIndex"/>: installs the GPU engine on the requested CUDA device.
/// </summary>
/// <remarks>
/// GPU detection always opens CUDA device 0, so the configured index used to be ignored (with a warning) and every build
/// on a multi-GPU machine ran on the first GPU. Detection adopts a GPU engine that is already current, so installing one
/// on the requested device before it runs is enough. Only CUDA selects a device by index; another forced backend keeps
/// its own selection and says the index was not applied.
/// </remarks>
internal static class GpuDeviceSelection
{
    /// <summary>
    /// Makes a CUDA engine on <paramref name="config"/>'s device current when that is not device 0 (which detection
    /// opens) and the current engine is not already on it. A device that does not exist or cannot be initialized selects
    /// the first GPU instead, with a warning, as <see cref="GpuAccelerationConfig.DeviceIndex"/> documents.
    /// </summary>
    internal static void ApplyRequestedDevice(GpuAccelerationConfig? config)
    {
        if (config is null) return;
        int index = config.DeviceIndex;
        if (index < 0)
            throw new ArgumentOutOfRangeException(nameof(config), index, "GpuAccelerationConfig.DeviceIndex cannot be negative.");

        int? current = CurrentCudaDeviceOrdinal();
        if (current == index) return;
        if (current is null && index == 0) return;   // detection opens device 0

        if (config.DeviceType != GpuDeviceType.Auto && config.DeviceType != GpuDeviceType.CUDA)
        {
            if (index != 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"[AiDotNet] GPU DeviceIndex {index} is applied to CUDA only; the {config.DeviceType} backend uses its default device.");
            return;
        }

        if (!CudaBackend.IsCudaAvailable) return;   // detection decides what to use instead

        if (TryInstall(index, current, out string? reason))
        {
            System.Diagnostics.Trace.TraceInformation($"[AiDotNet] GPU device {index} selected.");
            return;
        }

        System.Diagnostics.Trace.TraceWarning(
            $"[AiDotNet] GPU DeviceIndex {index} is not usable ({reason}); using the first available GPU.");

        // Detection adopts whatever GPU engine is current, so a previous build's device would otherwise stay selected.
        // Select the first GPU explicitly; when it cannot be initialized either, the current engine is left for
        // detection, which keeps its CPU fallback.
        if (current is not null && current != 0) TryInstall(0, current, out _);
    }

    /// <summary>
    /// Initializes a CUDA backend on <paramref name="index"/> and, only once that succeeded, makes it the current engine.
    /// </summary>
    private static bool TryInstall(int index, int? previous, out string? reason)
    {
        var backend = new CudaBackend(index);
        if (!backend.IsAvailable)
        {
            reason = backend.InitializationError ?? "the device could not be initialized";
            backend.Dispose();
            return false;
        }

        AiDotNetEngine.Current = new DirectGpuTensorEngine(new DirectGpuEngine(backend));
        if (previous is int ordinal && ordinal != index)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] Switched the process-wide CUDA engine from device {ordinal} to {index}. " +
                "Existing models that use the current engine will also use the new device.");
        }
        reason = null;
        return true;
    }

    /// <summary>The CUDA device the current engine runs on, or <c>null</c> when it is not a CUDA engine.</summary>
    internal static int? CurrentCudaDeviceOrdinal()
        => AiDotNetEngine.Current is DirectGpuTensorEngine engine
            && engine.GetBackend() is CudaBackend cuda
            && cuda.IsAvailable
                ? cuda.DeviceOrdinal
                : null;
}
