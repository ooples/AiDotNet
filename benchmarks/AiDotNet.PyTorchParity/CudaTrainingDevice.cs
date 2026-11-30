using System.Reflection;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;

namespace AiDotNet.PyTorchParity;

internal sealed class CudaTrainingDevice
{
    private readonly PropertyInfo _launches = typeof(DirectGpuTensorEngine).Assembly
        .GetType("AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe", throwOnError: true)!
        .GetProperty("TotalEver") ?? throw new MissingMemberException("CUDA kernel launch probe unavailable.");

    internal long LaunchCount => (long)_launches.GetValue(null)!;
    internal string Uuid { get; }

    internal CudaTrainingDevice()
    {
        if (!OperatingSystem.IsLinux() || AiDotNetEngine.Current.DirectGpu?.Backend is not CudaBackend ||
            cuDeviceGetCount(out int count) != 0 || count != 1 || cuDeviceGet(out int device, 0) != 0)
            throw new InvalidOperationException("A Linux CUDA worker requires exactly one visible physical CUDA device.");
        var bytes = new byte[16];
        if (cuDeviceGetUuid(bytes, device) != 0) throw new InvalidOperationException("CUDA device UUID unavailable.");
        Uuid = "GPU-" + Guid.ParseExact(Convert.ToHexString(bytes), "N").ToString("D");
        if (!Uuid.Equals(Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES"), StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("The CUDA driver UUID differs from the assigned device.");
    }

    [DllImport("libcuda.so.1")] private static extern int cuDeviceGetCount(out int count);
    [DllImport("libcuda.so.1")] private static extern int cuDeviceGet(out int device, int ordinal);
    [DllImport("libcuda.so.1")] private static extern int cuDeviceGetUuid([Out] byte[] uuid, int device);
}
