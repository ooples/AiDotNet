using System.Buffers;
using System.Numerics;
using SimdVector = System.Numerics.Vector<double>;

namespace AiDotNet.AnomalyDetection.AngleBased;

/// <summary>
/// The angle-based outlier factor shared by ABOD and FastABOD.
/// </summary>
internal static class AngleVariance
{
    // The moment reduction does m*d^2/2 ops vs OverPairs' m^2*d/2 ops, so moments win as soon as m > d.
    private const int MomentCrossoverFactor = 1;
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
        var pool = ArrayPool<double>.Shared;
        var u = pool.Rent(count * d);
        var norms = pool.Rent(count);
        var weights = pool.Rent(count);
        try
        {
            int m = 0;
            for (int i = 0; i < count; i++)
            {
                int row = (chosen is null ? i : chosen[start + i]) * d;
                int dst = m * d;
                double squared = 0.0;
                for (int j = 0; j < d; j++)
                {
                    double difference = points[row + j] - query[offset + j];
                    u[dst + j] = difference;
                    squared += difference * difference;
                }

                if (!(squared > 0.0)) continue;
                double invSq = 1.0 / squared;
                for (int j = 0; j < d; j++) u[dst + j] *= invSq;
                norms[m] = invSq;
                weights[m] = weighted ? Math.Sqrt(invSq) : 1.0;
                m++;
            }

            if (m < 2) return double.PositiveInfinity;
            return m > MomentCrossoverFactor * d && TryFromMoments(u, norms, weights, m, d, out double variance)
                ? variance
                : OverPairs(u, weights, m, d);
        }
        finally
        {
            pool.Return(u);
            pool.Return(norms);
            pool.Return(weights);
        }
    }

    // Weighted running mean and variance over all pairs: m^2 d / 2 operations, SIMD-accelerated dot product.
    private static double OverPairs(double[] u, double[] weights, int m, int d)
    {
        double total = 0.0;
        double mean = 0.0;
        double sum = 0.0;
        int simdWidth = SimdVector.Count;
        int simdEnd = d - (d % simdWidth);

        for (int a = 0; a < m; a++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            int offA = a * d;
            double wa = weights[a];
            for (int b = a + 1; b < m; b++)
            {
                int offB = b * d;
                double value = 0.0;
                int j = 0;
                if (Vector.IsHardwareAccelerated && simdEnd > 0)
                {
                    var acc = SimdVector.Zero;
                    for (; j < simdEnd; j += simdWidth)
                    {
                        acc += new SimdVector(u, offA + j) * new SimdVector(u, offB + j);
                    }
                    value = Vector.Dot(acc, SimdVector.One);
                }
                for (; j < d; j++) value += u[offA + j] * u[offB + j];

                double weight = wa * weights[b];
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
        var pool = ArrayPool<double>.Shared;
        var first = pool.Rent(d);
        var second = pool.Rent(d * d);
        Array.Clear(first, 0, d);
        Array.Clear(second, 0, d * d);
        try
        {
            double weightSum = 0.0;
            double weightSelf = 0.0;
            double firstSelf = 0.0;
            double secondSelf = 0.0;
            int simdWidth = SimdVector.Count;

            for (int a = 0; a < m; a++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                double w = weights[a];
                double ww = w * w;
                double na = norms[a];
                weightSum += w;
                weightSelf += ww;
                firstSelf += ww * na;
                secondSelf += ww * na * na;
                int offA = a * d;

                for (int j = 0; j < d; j++)
                {
                    double value = w * u[offA + j];
                    first[j] += value;
                    int rowJ = j * d;
                    int c = 0;
                    if (Vector.IsHardwareAccelerated && j + 1 >= simdWidth)
                    {
                        var vVal = new SimdVector(value);
                        int limit = (j + 1) - ((j + 1) % simdWidth);
                        for (; c < limit; c += simdWidth)
                        {
                            var prev = new SimdVector(second, rowJ + c);
                            var uVec = new SimdVector(u, offA + c);
                            (prev + vVal * uVec).CopyTo(second, rowJ + c);
                        }
                    }
                    for (; c <= j; c++) second[rowJ + c] += value * u[offA + c];
                }
            }

            double firstAll = 0.0;
            double secondAll = 0.0;
            for (int j = 0; j < d; j++)
            {
                firstAll += first[j] * first[j];
                int rowJ = j * d;
                for (int c = 0; c < j; c++) secondAll += 2.0 * second[rowJ + c] * second[rowJ + c];
                secondAll += second[rowJ + j] * second[rowJ + j];
            }

            double pairs = weightSum * weightSum - weightSelf;
            double mean = (firstAll - firstSelf) / pairs;
            variance = (secondAll - secondSelf) / pairs - mean * mean;
            if (double.IsNaN(variance) || double.IsInfinity(variance))
            {
                return false;
            }
            double rounding = MomentRoundoffFactor * m * ((secondAll + secondSelf) / pairs + 2.0 * Math.Abs(mean) * (firstAll + firstSelf) / pairs);
            return rounding <= MomentRelativeTolerance * variance;
        }
        finally
        {
            pool.Return(first);
            pool.Return(second);
        }
    }
}
