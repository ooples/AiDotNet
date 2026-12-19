using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// Floors per-input-channel activation scales derived from calibration statistics.
/// </summary>
/// <remarks>
/// A channel that never fires during calibration has a near-zero statistic, so any per-channel scale derived from it
/// (SmoothQuant smoothing factors, AWQ importance) underflows and the channel's quantization error explodes. Each value
/// is raised to at least <c>ratio</c> times the median over the channels of the same tensor. A ratio of 0 disables the
/// floor.
/// </remarks>
internal static class ActivationScaleFloor
{
    /// <summary>Returns a copy of <paramref name="perChannel"/> with every entry floored at ratio * median.</summary>
    internal static double[] Apply(double[] perChannel, double ratio)
    {
        var result = (double[])perChannel.Clone();
        if (!(ratio > 0) || result.Length == 0)
        {
            return result;
        }

        double floor = ratio * Median(perChannel);
        if (!(floor > 0))
        {
            return result;
        }

        for (int i = 0; i < result.Length; i++)
        {
            if (!(result[i] >= floor)) result[i] = floor;
        }
        return result;
    }

    /// <summary>Median of the finite entries (0 when there are none).</summary>
    internal static double Median(double[] values)
    {
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<double>.Current is null)
        {
            int n = values.Length;
            if (n == 0) return 0.0;
            var pool = ArrayPool<double>.Shared;
            double[] buf = pool.Rent(n);
            try
            {
                ref double src = ref MemoryMarshal.GetReference(values.AsSpan());
                ref double dst = ref MemoryMarshal.GetReference(buf.AsSpan());
                int count = 0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (!double.IsNaN(v) && !double.IsInfinity(v))
                    {
                        Unsafe.Add(ref dst, count++) = v;
                    }
                }

                if (count == 0) return 0.0;
                Array.Sort(buf, 0, count);
                int m = count >> 1;
                return (count & 1) == 1 ? Unsafe.Add(ref dst, m) : 0.5 * (Unsafe.Add(ref dst, m - 1) + Unsafe.Add(ref dst, m));
            }
            finally
            {
                pool.Return(buf);
            }
        }

        var sorted = values.Where(v => !double.IsNaN(v) && !double.IsInfinity(v)).ToArray();
        if (sorted.Length == 0) return 0;
        Array.Sort(sorted);
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    }
}
