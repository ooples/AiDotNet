using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Neighbors;

/// <summary>
/// Exact brute-force nearest-neighbor search over rows held as <c>double</c>: the distances of a block of queries to
/// every training row, and the k nearest of each, without the <c>[queries, train, features]</c> difference tensor.
/// </summary>
/// <remarks>
/// <para>
/// The distance to each training row is accumulated over the features in registers (SIMD lanes for the Euclidean
/// distance; O(d) work, nothing stored), so
/// a block of queries needs only its <c>[queries, train]</c> distances; the blocks run in parallel over the queries.
/// The distances are the direct ones -- <c>sqrt(sum (q - x)^2)</c>, <c>sum |q - x|</c>, <c>max |q - x|</c>,
/// <c>(sum |q - x|^p)^(1/p)</c> -- that the scaled engine norms reduce to wherever the powers do not overflow.
/// </para>
/// <para>
/// The k nearest are chosen by the partial selection sort the tensor path ran (at step i the first strictly smallest
/// remaining distance in the current arrangement is swapped into position i), so ties resolve exactly as before;
/// but it is replayed only over the candidates that can be chosen (the rows no farther than the k-th smallest
/// distance, found with a size-k heap), which makes the selection O(n log k) per query instead of k passes over n.
/// </para>
/// </remarks>
internal static class NeighborSearch
{
    /// <summary>Whether the fast search covers this element type and metric (cosine keeps its GEMM path).</summary>
    internal static bool Supports<T>(DistanceMetric metric)
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && metric != DistanceMetric.Cosine;

    /// <summary>The matrix as row-major doubles.</summary>
    internal static double[] RowMajor<T>(Matrix<T> matrix)
        => matrix.Rows == 0 || matrix.Columns == 0
            ? new double[matrix.Rows * matrix.Columns]
            : Tensor<T>.FromMatrix(matrix).Cast<double>().ToArray();

    /// <summary>
    /// The k nearest training rows of queries <paramref name="first"/> .. <paramref name="first"/> + rows - 1:
    /// their indices and distances, <c>[rows, k]</c> row-major, nearest first.
    /// </summary>
    /// <param name="roundToSingle">Compute every distance in float arithmetic, as a float model computes and compares them.</param>
    internal static void Nearest(
        double[] queries, int first, int rows, double[] train, int trainRows, int features, int k,
        DistanceMetric metric, double p, bool roundToSingle, double[] distanceBuffer, int[] indices, double[] distances)
    {
        bool euclidean = metric != DistanceMetric.Manhattan && metric != DistanceMetric.Chebyshev
            && (metric != DistanceMetric.Minkowski || Math.Abs(p - 2.0) <= 1e-12);
        int width = System.Numerics.Vector<double>.Count;
        bool simd = System.Numerics.Vector.IsHardwareAccelerated && features >= width;
        long work = (long)rows * trainRows * Math.Max(1, features);
        var options = new ParallelOptions { MaxDegreeOfParallelism = work >= 1 << 16 ? Environment.ProcessorCount : 1 };
        Parallel.For(0, rows, options, () => new SelectionScratch(k), (r, _, scratch) =>
        {
            int query = (first + r) * features;
            int rowStart = r * trainRows;
            for (int j = 0; j < trainRows; j++)
            {
                int point = j * features;
                distanceBuffer[rowStart + j] = roundToSingle
                    ? DistanceSingle(queries, query, train, point, features, metric, euclidean, p)
                    : Distance(queries, query, train, point, features, metric, euclidean, p, simd, width);
            }

            SelectNearest(distanceBuffer, rowStart, trainRows, k, scratch, indices, distances, r * k);
            return scratch;
        }, _ => { });
    }

    /// <summary>
    /// The distance between two rows in double. A Euclidean or Minkowski sum of powers that overflows or underflows
    /// is recomputed scaled by the largest |difference|, as <c>ClassifierBase.ScaledNorms</c> does, so rows far
    /// beyond the powers' range still order correctly.
    /// </summary>
    private static double Distance(
        double[] queries, int query, double[] train, int point, int features, DistanceMetric metric, bool euclidean,
        double p, bool simd, int width)
    {
        if (euclidean)
        {
            double sum = 0.0;
            int f = 0;
            if (simd)
            {
                var accumulator = System.Numerics.Vector<double>.Zero;
                for (; f <= features - width; f += width)
                {
                    var diff = new System.Numerics.Vector<double>(queries, query + f)
                        - new System.Numerics.Vector<double>(train, point + f);
                    accumulator += diff * diff;
                }

                sum = System.Numerics.Vector.Dot(accumulator, System.Numerics.Vector<double>.One);
            }

            for (; f < features; f++)
            {
                double diff = queries[query + f] - train[point + f];
                sum += diff * diff;
            }

            return sum > 0.0 && sum < double.MaxValue ? Math.Sqrt(sum) : ScaledDistance(queries, query, train, point, features, 2.0);
        }

        if (metric == DistanceMetric.Manhattan)
        {
            double sum = 0.0;
            for (int f = 0; f < features; f++) sum += Math.Abs(queries[query + f] - train[point + f]);
            return sum;
        }

        if (metric == DistanceMetric.Chebyshev)
        {
            double max = 0.0;
            for (int f = 0; f < features; f++) max = Math.Max(max, Math.Abs(queries[query + f] - train[point + f]));
            return max;
        }

        double powers = 0.0;
        for (int f = 0; f < features; f++) powers += Math.Pow(Math.Abs(queries[query + f] - train[point + f]), p);
        return powers > 0.0 && powers < double.MaxValue
            ? Math.Pow(powers, 1.0 / p)
            : ScaledDistance(queries, query, train, point, features, p);
    }

    // s * (sum (|d| / s)^p)^(1/p) with s = max |d|: no power can overflow or underflow to zero.
    private static double ScaledDistance(double[] queries, int query, double[] train, int point, int features, double p)
    {
        double scale = 0.0;
        for (int f = 0; f < features; f++) scale = Math.Max(scale, Math.Abs(queries[query + f] - train[point + f]));
        if (scale == 0.0 || double.IsInfinity(scale) || double.IsNaN(scale)) return scale;

        bool square = Math.Abs(p - 2.0) <= 1e-12;
        double sum = 0.0;
        for (int f = 0; f < features; f++)
        {
            double unit = Math.Abs(queries[query + f] - train[point + f]) / scale;
            sum += square ? unit * unit : Math.Pow(unit, p);
        }

        return scale * (square ? Math.Sqrt(sum) : Math.Pow(sum, 1.0 / p));
    }

    /// <summary>
    /// The distance a float model computes: every difference, power and sum rounded to float, as the element-wise
    /// float operations round them, with the same scaled fallback. (Rounding only the final double distance could
    /// break a tie the float arithmetic produces, and so pick a different neighbor.)
    /// </summary>
    private static double DistanceSingle(
        double[] queries, int query, double[] train, int point, int features, DistanceMetric metric, bool euclidean, double p)
    {
        if (metric == DistanceMetric.Chebyshev)
        {
            float max = 0f;
            for (int f = 0; f < features; f++) max = Math.Max(max, Math.Abs((float)queries[query + f] - (float)train[point + f]));
            return max;
        }

        if (metric == DistanceMetric.Manhattan)
        {
            float sum = 0f;
            for (int f = 0; f < features; f++) sum += Math.Abs((float)queries[query + f] - (float)train[point + f]);
            return sum;
        }

        float order = (float)p;
        float powers = 0f;
        for (int f = 0; f < features; f++)
        {
            float diff = Math.Abs((float)queries[query + f] - (float)train[point + f]);
            powers += euclidean ? diff * diff : (float)Math.Pow(diff, order);
        }

        if (powers > 0f && powers < float.MaxValue)
        {
            return euclidean ? (float)Math.Sqrt(powers) : (float)Math.Pow(powers, 1.0f / order);
        }

        float scale = 0f;
        for (int f = 0; f < features; f++) scale = Math.Max(scale, Math.Abs((float)queries[query + f] - (float)train[point + f]));
        if (scale == 0f || float.IsInfinity(scale) || float.IsNaN(scale)) return scale;

        float scaledSum = 0f;
        for (int f = 0; f < features; f++)
        {
            float unit = Math.Abs((float)queries[query + f] - (float)train[point + f]) / scale;
            scaledSum += euclidean ? unit * unit : (float)Math.Pow(unit, order);
        }

        return scale * (euclidean ? (float)Math.Sqrt(scaledSum) : (float)Math.Pow(scaledSum, 1.0f / order));
    }

    /// <summary>Per-thread buffers of the selection.</summary>
    private sealed class SelectionScratch
    {
        internal readonly double[] Heap;
        internal readonly List<int> CandidateRows = new();
        internal readonly List<int> CandidatePositions = new();

        internal SelectionScratch(int k)
        {
            Heap = new double[Math.Max(k, 1)];
        }
    }

    /// <summary>
    /// The partial selection sort over the row's distances, replayed over the candidates only.
    /// </summary>
    private static void SelectNearest(
        double[] buffer, int start, int n, int k, SelectionScratch scratch, int[] indices, double[] distances, int output)
    {
        // The k-th smallest distance (NaN ranks last): a max-heap of the k smallest seen so far.
        var heap = scratch.Heap;
        int size = 0;
        for (int j = 0; j < n; j++)
        {
            double value = Key(buffer[start + j]);
            if (size < k)
            {
                int child = size++;
                heap[child] = value;
                while (child > 0)
                {
                    int parent = (child - 1) / 2;
                    if (heap[parent] >= heap[child]) break;
                    (heap[parent], heap[child]) = (heap[child], heap[parent]);
                    child = parent;
                }
            }
            else if (value < heap[0])
            {
                heap[0] = value;
                int parent = 0;
                while (true)
                {
                    int left = 2 * parent + 1, right = left + 1, largest = parent;
                    if (left < size && heap[left] > heap[largest]) largest = left;
                    if (right < size && heap[right] > heap[largest]) largest = right;
                    if (largest == parent) break;
                    (heap[parent], heap[largest]) = (heap[largest], heap[parent]);
                    parent = largest;
                }
            }
        }

        double threshold = heap[0];

        // Only rows no farther than the threshold can be chosen. Each keeps its position in the arrangement; the
        // rows above the threshold only ever occupy positions, which matters solely when a swap moves a candidate.
        var rows = scratch.CandidateRows;
        var positions = scratch.CandidatePositions;
        rows.Clear();
        positions.Clear();
        for (int j = 0; j < n; j++)
        {
            if (Key(buffer[start + j]) <= threshold)
            {
                rows.Add(j);
                positions.Add(j);
            }
        }

        for (int i = 0; i < k; i++)
        {
            // The first strictly smallest remaining distance in the current arrangement.
            int best = -1;
            for (int c = 0; c < rows.Count; c++)
            {
                if (best < 0) { best = c; continue; }
                double value = Key(buffer[start + rows[c]]);
                double bestValue = Key(buffer[start + rows[best]]);
                if (value < bestValue || (value == bestValue && positions[c] < positions[best])) best = c;
            }

            int chosen = rows[best];
            int chosenPosition = positions[best];

            // The swap: whatever sits at position i moves to where the chosen row was.
            for (int c = 0; c < rows.Count; c++)
            {
                if (positions[c] == i)
                {
                    positions[c] = chosenPosition;
                    break;
                }
            }

            int last = rows.Count - 1;
            rows[best] = rows[last];
            positions[best] = positions[last];
            rows.RemoveAt(last);
            positions.RemoveAt(last);

            indices[output + i] = chosen;
            distances[output + i] = buffer[start + chosen];
        }
    }

    // The ordering key of a distance: NaN compares above every number.
    private static double Key(double value) => double.IsNaN(value) ? double.PositiveInfinity : value;
}
