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
        var sorted = values.Where(v => !double.IsNaN(v) && !double.IsInfinity(v)).ToArray();
        if (sorted.Length == 0) return 0;
        Array.Sort(sorted);
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    }
}
