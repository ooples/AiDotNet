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

    /// <summary>
    /// Whether a search should go through a space-partitioning tree: always for <see cref="KNNAlgorithm.KDTree"/> and
    /// <see cref="KNNAlgorithm.BallTree"/>, never for <see cref="KNNAlgorithm.BruteForce"/> (or the cosine metric,
    /// which no metric tree bounds), and for <see cref="KNNAlgorithm.Auto"/> by scikit-learn's rule: a tree unless
    /// there are more than 15 features or k is at least half the training set.
    /// </summary>
    internal static bool UseTree(KNNAlgorithm algorithm, DistanceMetric metric, int trainRows, int features, int k)
    {
        if (metric == DistanceMetric.Cosine || algorithm == KNNAlgorithm.BruteForce || trainRows == 0) return false;
        if (algorithm == KNNAlgorithm.KDTree || algorithm == KNNAlgorithm.BallTree) return true;
        return features <= 15 && k < trainRows / 2;
    }

    /// <summary>
    /// An exact k-nearest-neighbor tree over row-major double rows: a k-d tree (axis-aligned box bounds) or a ball
    /// tree (centre and radius bounds), split at the median of the widest feature until a node holds at most
    /// <c>leafSize</c> rows.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A query first finds the k-th smallest distance with a bounded depth-first search, then collects every row no
    /// farther than it and replays the brute-force selection over those rows in row order, so the neighbors, their
    /// order and every tie are exactly the brute-force answer. Distances are the same functions the brute-force
    /// search uses; the node bounds only decide which rows are measured, with a relative slack (1e-9 in double,
    /// 1e-4 for float models) so rounding can never prune a row that belongs in the answer.
    /// </para>
    /// <para>
    /// Rows containing a NaN or an infinity cannot be placed by a bound, so a tree is not built over them
    /// (<see cref="Usable"/> is false and the caller searches by brute force).
    /// </para>
    /// </remarks>
    internal sealed class Tree
    {
        private readonly double[] _train;
        private readonly int _n, _features;
        private readonly bool _ball;
        private readonly DistanceMetric _metric;
        private readonly double _p;
        private readonly bool _euclidean;
        private readonly int[] _order;
        private readonly List<int> _start = new(), _end = new(), _left = new(), _right = new();
        private readonly List<double> _low = new(), _high = new(), _center = new(), _radius = new();

        internal Tree(double[] train, int trainRows, int features, int leafSize, bool ball, DistanceMetric metric, double p)
        {
            _train = train;
            _n = trainRows;
            _features = features;
            _ball = ball;
            _metric = metric;
            _p = p;
            _euclidean = metric != DistanceMetric.Manhattan && metric != DistanceMetric.Chebyshev
                && (metric != DistanceMetric.Minkowski || Math.Abs(p - 2.0) <= 1e-12);
            _order = new int[trainRows];
            for (int i = 0; i < trainRows; i++) _order[i] = i;

            Usable = true;
            foreach (double value in train)
            {
                if (double.IsNaN(value) || double.IsInfinity(value))
                {
                    Usable = false;
                    return;
                }
            }

            if (trainRows > 0)
            {
                var keys = new double[trainRows];
                Build(0, trainRows, Math.Max(1, leafSize), keys);
            }
        }

        /// <summary>Whether the tree was built (every training value is finite).</summary>
        internal bool Usable { get; }

        /// <summary>Lays out rows [start, end) as a node and its subtree; returns the node's index.</summary>
        private int Build(int start, int end, int leafSize, double[] keys)
        {
            int node = _start.Count;
            _start.Add(start);
            _end.Add(end);
            _left.Add(-1);
            _right.Add(-1);
            int widest = 0;
            double widestSpread = -1.0;
            int baseIndex = _low.Count;
            for (int f = 0; f < _features; f++)
            {
                double low = double.PositiveInfinity, high = double.NegativeInfinity;
                for (int r = start; r < end; r++)
                {
                    double value = _train[_order[r] * _features + f];
                    if (value < low) low = value;
                    if (value > high) high = value;
                }

                _low.Add(low);
                _high.Add(high);
                if (high - low > widestSpread)
                {
                    widestSpread = high - low;
                    widest = f;
                }
            }

            // The ball: the centroid and the farthest row from it under the metric.
            for (int f = 0; f < _features; f++)
            {
                double sum = 0.0;
                for (int r = start; r < end; r++) sum += _train[_order[r] * _features + f];
                _center.Add(sum / (end - start));
            }

            double[] center = _center.GetRange(baseIndex, _features).ToArray();
            double radius = 0.0;
            for (int r = start; r < end; r++)
            {
                radius = Math.Max(radius, Distance(
                    center, 0, _train, _order[r] * _features, _features, _metric, _euclidean, _p, false, 1));
            }

            // Rounded up a little, so rounding in the radius can never make the bound exceed a row's distance.
            _radius.Add(radius * (1.0 + 1e-12));

            if (end - start <= leafSize || widestSpread <= 0.0)
            {
                return node;
            }

            for (int r = start; r < end; r++) keys[r] = _train[_order[r] * _features + widest];
            Array.Sort(keys, _order, start, end - start);
            int middle = start + (end - start) / 2;
            _left[node] = Build(start, middle, leafSize, keys);
            _right[node] = Build(middle, end, leafSize, keys);
            return node;
        }

        // The smallest distance from the query to any row of the node (a lower bound, before the slack).
        private double LowerBound(int node, double[] queries, int query)
        {
            int offset = node * _features;
            if (_ball)
            {
                double toCenter = 0.0;
                switch (_metric)
                {
                    case DistanceMetric.Manhattan:
                        for (int f = 0; f < _features; f++) toCenter += Math.Abs(queries[query + f] - _center[offset + f]);
                        break;
                    case DistanceMetric.Chebyshev:
                        for (int f = 0; f < _features; f++) toCenter = Math.Max(toCenter, Math.Abs(queries[query + f] - _center[offset + f]));
                        break;
                    default:
                        double order = _euclidean ? 2.0 : _p;
                        for (int f = 0; f < _features; f++) toCenter += Math.Pow(Math.Abs(queries[query + f] - _center[offset + f]), order);
                        toCenter = Math.Pow(toCenter, 1.0 / order);
                        break;
                }

                return Math.Max(0.0, toCenter - _radius[node]);
            }

            double bound = 0.0;
            for (int f = 0; f < _features; f++)
            {
                double value = queries[query + f];
                double gap = value < _low[offset + f] ? _low[offset + f] - value
                    : value > _high[offset + f] ? value - _high[offset + f] : 0.0;
                switch (_metric)
                {
                    case DistanceMetric.Manhattan: bound += gap; break;
                    case DistanceMetric.Chebyshev: bound = Math.Max(bound, gap); break;
                    default: bound += _euclidean ? gap * gap : Math.Pow(gap, _p); break;
                }
            }

            return _metric == DistanceMetric.Manhattan || _metric == DistanceMetric.Chebyshev ? bound
                : _euclidean ? Math.Sqrt(bound) : Math.Pow(bound, 1.0 / _p);
        }

        /// <summary>The k nearest rows of each query, exactly as <see cref="NeighborSearch.Nearest"/> returns them.</summary>
        internal void Nearest(double[] queries, int first, int rows, int k, bool single, int[] indices, double[] distances)
        {
            int width = System.Numerics.Vector<double>.Count;
            bool simd = System.Numerics.Vector.IsHardwareAccelerated && _features >= width;
            double slack = single ? 1e-4 : 1e-9;
            var options = new ParallelOptions { MaxDegreeOfParallelism = rows >= 64 ? Environment.ProcessorCount : 1 };
            Parallel.For(0, rows, options, () => new SelectionScratch(k), (r, _, scratch) =>
            {
                int query = (first + r) * _features;
                double Measure(int row) => single
                    ? DistanceSingle(queries, query, _train, row * _features, _features, _metric, _euclidean, _p)
                    : Distance(queries, query, _train, row * _features, _features, _metric, _euclidean, _p, simd, width);
                bool Pruned(int node, double threshold)
                {
                    double bound = LowerBound(node, queries, query);
                    return bound > threshold + slack * Math.Abs(threshold);
                }

                // 1. The k-th smallest distance: a max-heap of the k smallest measured so far.
                var heap = scratch.Heap;
                int size = 0;
                var stack = scratch.Stack;
                stack.Clear();
                stack.Add(0);
                while (stack.Count > 0)
                {
                    int node = stack[stack.Count - 1];
                    stack.RemoveAt(stack.Count - 1);
                    if (size == k && Pruned(node, heap[0])) continue;
                    if (_left[node] < 0)
                    {
                        for (int i = _start[node]; i < _end[node]; i++)
                        {
                            double value = Key(Measure(_order[i]));
                            if (size < k)
                            {
                                PushHeap(heap, ref size, value);
                            }
                            else if (value < heap[0])
                            {
                                ReplaceTop(heap, size, value);
                            }
                        }

                        continue;
                    }

                    // The nearer child is searched first (pushed last).
                    int left = _left[node], right = _right[node];
                    if (LowerBound(left, queries, query) <= LowerBound(right, queries, query))
                    {
                        stack.Add(right);
                        stack.Add(left);
                    }
                    else
                    {
                        stack.Add(left);
                        stack.Add(right);
                    }
                }

                double threshold = heap[0];

                // 2. Every row no farther than it, in row order, then the brute-force selection over them.
                scratch.ClearCandidates();
                stack.Add(0);
                while (stack.Count > 0)
                {
                    int node = stack[stack.Count - 1];
                    stack.RemoveAt(stack.Count - 1);
                    if (Pruned(node, threshold)) continue;
                    if (_left[node] < 0)
                    {
                        for (int i = _start[node]; i < _end[node]; i++)
                        {
                            double value = Measure(_order[i]);
                            if (Key(value) <= threshold) scratch.AddCandidate(_order[i], value);
                        }

                        continue;
                    }

                    stack.Add(_right[node]);
                    stack.Add(_left[node]);
                }

                scratch.SortCandidatesByRow();
                Replay(scratch, k, indices, distances, r * k);
                return scratch;
            }, _ => { });
        }
    }

    private static void PushHeap(double[] heap, ref int size, double value)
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

    private static void ReplaceTop(double[] heap, int size, double value)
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

    /// <summary>Per-thread buffers of the selection.</summary>
    private sealed class SelectionScratch
    {
        internal readonly double[] Heap;
        internal readonly List<int> CandidateRows = new();
        internal readonly List<int> CandidatePositions = new();
        internal readonly List<double> CandidateValues = new();
        internal readonly List<int> Stack = new();
        private int[] _sortRows = Array.Empty<int>();
        private double[] _sortValues = Array.Empty<double>();

        internal SelectionScratch(int k)
        {
            Heap = new double[Math.Max(k, 1)];
        }

        internal void ClearCandidates()
        {
            CandidateRows.Clear();
            CandidatePositions.Clear();
            CandidateValues.Clear();
        }

        internal void AddCandidate(int row, double value)
        {
            CandidateRows.Add(row);
            CandidatePositions.Add(row);
            CandidateValues.Add(value);
        }

        /// <summary>Puts the candidates in increasing row order (each still at its own position).</summary>
        internal void SortCandidatesByRow()
        {
            int count = CandidateRows.Count;
            if (_sortRows.Length < count)
            {
                _sortRows = new int[count];
                _sortValues = new double[count];
            }

            CandidateRows.CopyTo(_sortRows);
            CandidateValues.CopyTo(_sortValues);
            Array.Sort(_sortRows, _sortValues, 0, count);
            ClearCandidates();
            for (int c = 0; c < count; c++) AddCandidate(_sortRows[c], _sortValues[c]);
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
            if (size < k) PushHeap(heap, ref size, value);
            else if (value < heap[0]) ReplaceTop(heap, size, value);
        }

        double threshold = heap[0];

        // Only rows no farther than the threshold can be chosen. Each keeps its position in the arrangement; the
        // rows above the threshold only ever occupy positions, which matters solely when a swap moves a candidate.
        scratch.ClearCandidates();
        for (int j = 0; j < n; j++)
        {
            double value = buffer[start + j];
            if (Key(value) <= threshold) scratch.AddCandidate(j, value);
        }

        Replay(scratch, k, indices, distances, output);
    }

    /// <summary>
    /// The partial selection sort (at step i the first strictly smallest remaining distance in the current
    /// arrangement is swapped into position i), run over the candidates in <paramref name="scratch"/>: every row no
    /// farther than the k-th smallest distance, in increasing row order, each at its starting position (its row).
    /// </summary>
    private static void Replay(SelectionScratch scratch, int k, int[] indices, double[] distances, int output)
    {
        var rows = scratch.CandidateRows;
        var positions = scratch.CandidatePositions;
        var values = scratch.CandidateValues;
        for (int i = 0; i < k; i++)
        {
            int best = -1;
            for (int c = 0; c < rows.Count; c++)
            {
                if (best < 0) { best = c; continue; }
                double value = Key(values[c]);
                double bestValue = Key(values[best]);
                if (value < bestValue || (value == bestValue && positions[c] < positions[best])) best = c;
            }

            int chosen = rows[best];
            int chosenPosition = positions[best];
            double chosenValue = values[best];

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
            values[best] = values[last];
            rows.RemoveAt(last);
            positions.RemoveAt(last);
            values.RemoveAt(last);

            indices[output + i] = chosen;
            distances[output + i] = chosenValue;
        }
    }

    // The ordering key of a distance: NaN compares above every number.
    private static double Key(double value) => double.IsNaN(value) ? double.PositiveInfinity : value;
}
