using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.AngleBased;

/// <summary>
/// The angle-based outlier factor shared by ABOD and FastABOD.
/// </summary>
internal static class AngleVariance
{
    // The moment reduction builds a d-by-d matrix. Prefer direct pairs until that setup is amortized.
    private const int MomentCrossoverFactor = 4;
    // Allow several double ulps per accumulated term. Fall back to pairs if subtracting moments
    // could lose the ten significant digits used by the reference comparison.
    private const double MomentRoundoffFactor = 1e-15;
    private const double MomentRelativeTolerance = 1e-10;

    /// <summary>
    /// The variance of &lt;PA, PB&gt; / (|PA|^2 |PB|^2) over the pairs of points A, B (Kriegel et al. 2008).
    /// </summary>
    /// <param name="points">Rows of d values, end to end.</param>
    /// <param name="chosen">The rows that take part, from <paramref name="start"/> on; null takes all of them.</param>
    /// <param name="start">Where the chosen rows start.</param>
    /// <param name="count">The number of rows that take part.</param>
    /// <param name="d">The number of columns.</param>
    /// <param name="query">The values that hold P.</param>
    /// <param name="offset">Where P starts.</param>
    /// <param name="weighted">
    /// Whether a pair weighs 1 / (|PA| |PB|), as in the paper's ABOF; otherwise all pairs weigh the same, as in PyOD.
    /// </param>
    /// <returns>
    /// The variance. Points equal to P form no angle and are left out. With fewer than two others P sits on a pile of
    /// duplicates, the densest place there is, and the variance is infinite.
    /// </returns>
    internal static double Compute(double[] points, int[]? chosen, int start, int count, int d, double[] query, int offset, bool weighted)
    {
        // u = PA / |PA|^2, so a pair's value is u_A . u_B
        var u = new double[count * d];
        var norms = new double[count];
        var weights = new double[count];
        int m = 0;
        for (int i = 0; i < count; i++)
        {
            int row = (chosen is null ? i : chosen[start + i]) * d;
            double squared = 0.0;
            for (int j = 0; j < d; j++)
            {
                double difference = points[row + j] - query[offset + j];
                u[m * d + j] = difference;
                squared += difference * difference;
            }

            if (!(squared > 0.0)) continue;
            for (int j = 0; j < d; j++) u[m * d + j] /= squared;
            norms[m] = 1.0 / squared;
            weights[m] = weighted ? 1.0 / Math.Sqrt(squared) : 1.0;
            m++;
        }

        if (m < 2) return double.PositiveInfinity;
        return m > MomentCrossoverFactor * d && TryFromMoments(u, norms, weights, m, d, out double variance)
            ? variance
            : OverPairs(u, weights, m, d);
    }

    // Weighted running mean and variance over all pairs: m^2 d / 2 operations.
    private static double OverPairs(double[] u, double[] weights, int m, int d)
    {
        double total = 0.0;
        double mean = 0.0;
        double sum = 0.0;
        for (int a = 0; a < m; a++)
        {
            // Not for every a: with the few neighbors of FastABOD the check would cost more than the pairs
            if ((a & 255) == 255) AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            for (int b = a + 1; b < m; b++)
            {
                double value = 0.0;
                for (int j = 0; j < d; j++) value += u[a * d + j] * u[b * d + j];
                double weight = weights[a] * weights[b];
                total += weight;
                double deviation = value - mean;
                mean += deviation * weight / total;
                sum += weight * deviation * (value - mean);
            }
        }

        return sum / total;
    }

    // The same variance in m d^2 operations. A sum over pairs is half of (the sum over all ordered pairs minus the pairs of
    // a point with itself), and over ordered pairs the values and their squares are |sum w u|^2 and |sum w u u'|^2.
    // False when the subtractions could lose more than about ten of the sixteen digits' worth of accuracy asked for.
    private static bool TryFromMoments(double[] u, double[] norms, double[] weights, int m, int d, out double variance)
    {
        var first = new double[d];
        var second = new double[d * d];
        double weightSum = 0.0;
        double weightSelf = 0.0;
        double firstSelf = 0.0;
        double secondSelf = 0.0;
        for (int a = 0; a < m; a++)
        {
            double w = weights[a];
            weightSum += w;
            weightSelf += w * w;
            firstSelf += w * w * norms[a];
            secondSelf += w * w * norms[a] * norms[a];
            for (int j = 0; j < d; j++)
            {
                double value = w * u[a * d + j];
                first[j] += value;
                for (int c = 0; c <= j; c++) second[j * d + c] += value * u[a * d + c];
            }
        }

        double firstAll = 0.0;
        double secondAll = 0.0;
        for (int j = 0; j < d; j++)
        {
            firstAll += first[j] * first[j];
            for (int c = 0; c < j; c++) secondAll += 2.0 * second[j * d + c] * second[j * d + c];
            secondAll += second[j * d + j] * second[j * d + j];
        }

        double pairs = weightSum * weightSum - weightSelf;
        double mean = (firstAll - firstSelf) / pairs;
        variance = (secondAll - secondSelf) / pairs - mean * mean;
        double rounding = MomentRoundoffFactor * m * ((secondAll + secondSelf) / pairs + 2.0 * Math.Abs(mean) * (firstAll + firstSelf) / pairs);
        return rounding <= MomentRelativeTolerance * variance;
    }
}
