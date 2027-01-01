using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// Exact k-nearest-neighbour search on rows stored end to end.
/// </summary>
/// <remarks>
/// A k-d tree answers the queries in low dimension and a bounded linear scan in high dimension, where a tree
/// cannot prune; both return the same neighbours. Ties in distance are broken by the lower row index, so the
/// result does not depend on the method or on the number of threads. The box distance used for pruning is summed
/// over the same dimensions in the same lanes and order as a point distance, and every operation is monotone under
/// rounding, so it never exceeds the computed distance of a point inside the box and no neighbour is pruned.
/// </remarks>
internal sealed class NeighborSearch
{
    // scikit-learn's algorithm='auto' limits: a tree up to 15 dimensions, and only when k is below n / 2.
    private const int MaxTreeDimensions = 15;
    private const int LeafSize = 16;
    // Below four leaves, traversing a tree is more work than scanning. For larger trees, estimate
    // four initial leaves and one more per requested neighbour when deciding whether to parallelize.
    private const int MinimumTreeLeaves = 4;
    private const int EstimatedInitialLeaves = 4;
    private const int EstimatedLeavesPerNeighbor = 1;

    private readonly double[] _points;
    private readonly int[] _rows;
    private readonly int _n;
    private readonly int _d;
    private readonly DistanceMetricType _metric;
    private readonly List<Node> _nodes = new List<Node>();
    private double[] _boxes = Array.Empty<double>();

    private struct Node
    {
        public int Start;
        public int End;
        public int Left;
        public int Right;
        public int MinRow;
        public bool SinglePoint;
    }

    private NeighborSearch(double[] reference, int n, int d, bool useTree, DistanceMetricType metric)
    {
        _metric = metric;
        _n = n;
        _d = d;
        _rows = new int[n];
        for (int i = 0; i < n; i++)
        {
            _rows[i] = i;
        }

        if (!useTree)
        {
            _points = reference;
            return;
        }

        var boxes = new List<double>();
        BuildNode(reference, 0, n, boxes);
        _boxes = boxes.ToArray();

        // Points in leaf order, so a leaf is one contiguous read
        _points = new double[reference.Length];
        for (int i = 0; i < n; i++)
        {
            Array.Copy(reference, _rows[i] * d, _points, i * d, d);
        }
    }

    /// <summary>
    /// Finds the k nearest reference rows of every query row, nearest first.
    /// </summary>
    /// <param name="query">The query rows, end to end ([m, d]).</param>
    /// <param name="m">The number of query rows.</param>
    /// <param name="reference">The reference rows, end to end ([n, d]).</param>
    /// <param name="n">The number of reference rows.</param>
    /// <param name="d">The number of features.</param>
    /// <param name="k">The number of neighbours, at most n (n - 1 when a row excludes itself).</param>
    /// <param name="excludeSelf">Whether query row i must not return reference row i.</param>
    /// <param name="indices">The reference row of every neighbour ([m, k]).</param>
    /// <param name="metric">The distance; Mahalanobis is Euclidean on whitened rows and is not accepted here.</param>
    /// <returns>The distances ([m, k]), squared for the Euclidean metric.</returns>
    internal static double[] Find(double[] query, int m, double[] reference, int n, int d, int k, bool excludeSelf,
        out int[] indices, DistanceMetricType metric = DistanceMetricType.Euclidean)
    {
        int available = excludeSelf ? n - 1 : n;
        if (k < 1 || k > available)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                $"The number of neighbours must be between 1 and {available}. Got {k}.");
        }

        bool boxed = metric == DistanceMetricType.Euclidean || metric == DistanceMetricType.Manhattan;
        bool useTree = boxed && d <= MaxTreeDimensions && k < n / 2 && n > MinimumTreeLeaves * LeafSize;
        var search = new NeighborSearch(reference, n, d, useTree, metric);
        var distances = new double[checked(m * k)];
        var rows = new int[m * k];
        long visited = LeafSize * (EstimatedInitialLeaves + (long)EstimatedLeavesPerNeighbor * k);
        long work = (long)m * d * (useTree ? Math.Min(n, visited) : n);
        var cancellation = BuildCancellation.Token;
        CpuParallelSettings.ParallelForOrSerial(0, m, work, i =>
        {
            cancellation.ThrowIfCancellationRequested();
            var nearest = new Nearest(query, i * d, distances, rows, i * k, k, excludeSelf ? i : -1);
            if (useTree)
            {
                search.Visit(0, search.BoxDistance(0, query, i * d), ref nearest);
            }
            else
            {
                search.Scan(0, n, false, ref nearest);
            }
        });

        indices = rows;
        return distances;
    }

    // The k best candidates of one query, kept sorted by (distance, row) in the caller's output arrays.
    private struct Nearest
    {
        public readonly double[] Query;
        public readonly int QueryOffset;
        private readonly double[] _distances;
        private readonly int[] _rows;
        private readonly int _offset;
        private readonly int _k;
        private readonly int _excluded;
        private int _count;

        public Nearest(double[] query, int queryOffset, double[] distances, int[] rows, int offset, int k, int excluded)
        {
            Query = query;
            QueryOffset = queryOffset;
            _distances = distances;
            _rows = rows;
            _offset = offset;
            _k = k;
            _excluded = excluded;
            _count = 0;
        }

        // Whether a candidate at this distance and row would be kept.
        public bool Accepts(double distance, int row)
        {
            if (_count < _k)
            {
                return true;
            }

            double worst = _distances[_offset + _k - 1];
            return distance < worst || (distance == worst && row < _rows[_offset + _k - 1]);
        }

        // The largest distance that can still be kept.
        public double Worst => _count < _k ? double.PositiveInfinity : _distances[_offset + _k - 1];

        public void Add(double distance, int row)
        {
            if (row == _excluded)
            {
                return;
            }

            int position = _offset + (_count < _k ? _count++ : _k - 1);
            while (position > _offset
                && (_distances[position - 1] > distance
                    || (_distances[position - 1] == distance && _rows[position - 1] > row)))
            {
                _distances[position] = _distances[position - 1];
                _rows[position] = _rows[position - 1];
                position--;
            }

            _distances[position] = distance;
            _rows[position] = row;
        }
    }

    // Reads the points in [start, end). For a node whose points are all the same, rows ascend at one distance,
    // so the first one refused ends the scan.
    private void Scan(int start, int end, bool singlePoint, ref Nearest nearest)
    {
        var points = _points;
        var query = nearest.Query;
        int queryOffset = nearest.QueryOffset;
        for (int i = start; i < end; i++)
        {
            int offset = i * _d;
            double sum = _metric != DistanceMetricType.Euclidean ? Distance(_metric, query, queryOffset, points, offset, _d)
                : _d <= MaxTreeDimensions ? SquaredDistance(query, queryOffset, points, offset, _d)
                : SquaredDistance(query, queryOffset, points, offset, _d, nearest.Worst);
            int row = _rows[i];
            if (nearest.Accepts(sum, row))
            {
                nearest.Add(sum, row);
            }
            else if (singlePoint)
            {
                return;
            }
        }
    }

    // Summed in the same lanes and order as BoxDistance, which keeps the pruning exact (see the remarks of the class).
    private static double SquaredDistance(double[] a, int aOffset, double[] b, int bOffset, int d)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        int j = 0;
        double sum = 0.0;
        if (d >= lanes)
        {
            var total = System.Numerics.Vector<double>.Zero;
            for (; j <= d - lanes; j += lanes)
            {
                var difference = new System.Numerics.Vector<double>(a, aOffset + j) - new System.Numerics.Vector<double>(b, bOffset + j);
                total += difference * difference;
            }

            sum = System.Numerics.Vector.Dot(total, System.Numerics.Vector<double>.One);
        }

        for (; j < d; j++)
        {
            double difference = a[aOffset + j] - b[bOffset + j];
            sum += difference * difference;
        }

        return sum;
    }

    // For many dimensions. Four sums at once keep the additions from waiting for each other, and a row is given up as soon
    // as its partial sum exceeds the limit: adding squares never lowers a sum, so the full distance would exceed it too.
    private static double SquaredDistance(double[] a, int aOffset, double[] b, int bOffset, int d, double limit)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        int step = 4 * lanes;
        var one = System.Numerics.Vector<double>.One;
        var first = System.Numerics.Vector<double>.Zero;
        var second = first;
        var third = first;
        var fourth = first;
        int j = 0;
        for (int block = 0; j <= d - step; j += step, block++)
        {
            var d1 = new System.Numerics.Vector<double>(a, aOffset + j) - new System.Numerics.Vector<double>(b, bOffset + j);
            var d2 = new System.Numerics.Vector<double>(a, aOffset + j + lanes)
                - new System.Numerics.Vector<double>(b, bOffset + j + lanes);
            var d3 = new System.Numerics.Vector<double>(a, aOffset + j + 2 * lanes)
                - new System.Numerics.Vector<double>(b, bOffset + j + 2 * lanes);
            var d4 = new System.Numerics.Vector<double>(a, aOffset + j + 3 * lanes)
                - new System.Numerics.Vector<double>(b, bOffset + j + 3 * lanes);
            first += d1 * d1;
            second += d2 * d2;
            third += d3 * d3;
            fourth += d4 * d4;
            if ((block & 1) == 1)
            {
                double partial = System.Numerics.Vector.Dot((first + second) + (third + fourth), one);
                if (partial > limit) return partial;
            }
        }

        double sum = System.Numerics.Vector.Dot((first + second) + (third + fourth), one);
        for (; j < d; j++)
        {
            double difference = a[aOffset + j] - b[bOffset + j];
            sum += difference * difference;
        }

        return sum;
    }

    /// <summary>
    /// The distance between two rows of d values, by scikit-learn's pairwise formulas. Mahalanobis is Euclidean on
    /// whitened rows and is not accepted here.
    /// </summary>
    internal static double Distance(DistanceMetricType metric, double[] a, int aOffset, double[] b, int bOffset, int d)
    {
        double first = 0.0;
        double second = 0.0;
        double third = 0.0;
        switch (metric)
        {
            case DistanceMetricType.Euclidean:
                for (int j = 0; j < d; j++)
                {
                    double difference = a[aOffset + j] - b[bOffset + j];
                    first += difference * difference;
                }

                return Math.Sqrt(first);

            case DistanceMetricType.Manhattan:
                for (int j = 0; j < d; j++) first += Math.Abs(a[aOffset + j] - b[bOffset + j]);
                return first;

            case DistanceMetricType.Cosine:
                for (int j = 0; j < d; j++)
                {
                    first += a[aOffset + j] * b[bOffset + j];
                    second += a[aOffset + j] * a[aOffset + j];
                    third += b[bOffset + j] * b[bOffset + j];
                }

                // A zero row has no direction: its distance is 1 to every other row
                if (!(second > 0.0) || !(third > 0.0)) return 1.0;
                return Math.Max(0.0, Math.Min(2.0, 1.0 - first / (Math.Sqrt(second) * Math.Sqrt(third))));

            case DistanceMetricType.Hamming:
                for (int j = 0; j < d; j++) if (a[aOffset + j] != b[bOffset + j]) first++;
                return first / d;

            case DistanceMetricType.Jaccard:
                for (int j = 0; j < d; j++)
                {
                    bool inA = a[aOffset + j] != 0.0;
                    bool inB = b[bOffset + j] != 0.0;
                    if (inA != inB) first++;
                    if (inA || inB) second++;
                }

                return second > 0.0 ? first / second : 0.0;

            default:
                throw new NotSupportedException($"The {metric} distance is not supported by this search.");
        }
    }

    private void Visit(int nodeIndex, double boxDistance, ref Nearest nearest)
    {
        var node = _nodes[nodeIndex];
        if (!nearest.Accepts(boxDistance, node.MinRow))
        {
            return;
        }

        if (node.Left < 0)
        {
            Scan(node.Start, node.End, node.SinglePoint, ref nearest);
            return;
        }

        double left = BoxDistance(node.Left, nearest.Query, nearest.QueryOffset);
        double right = BoxDistance(node.Right, nearest.Query, nearest.QueryOffset);
        if (left <= right)
        {
            Visit(node.Left, left, ref nearest);
            Visit(node.Right, right, ref nearest);
        }
        else
        {
            Visit(node.Right, right, ref nearest);
            Visit(node.Left, left, ref nearest);
        }
    }

    // Squared distance from the query to the node's bounding box (0 inside it).
    private double BoxDistance(int nodeIndex, double[] query, int queryOffset)
    {
        int offset = nodeIndex * 2 * _d;
        double sum = 0.0;
        int j = 0;
        int lanes = System.Numerics.Vector<double>.Count;
        if (_metric == DistanceMetricType.Euclidean && _d >= lanes)
        {
            var total = System.Numerics.Vector<double>.Zero;
            for (; j <= _d - lanes; j += lanes)
            {
                var value = new System.Numerics.Vector<double>(query, queryOffset + j);
                var below = new System.Numerics.Vector<double>(_boxes, offset + j) - value;
                var above = value - new System.Numerics.Vector<double>(_boxes, offset + _d + j);
                var difference = System.Numerics.Vector.Max(System.Numerics.Vector.Max(below, above),
                    System.Numerics.Vector<double>.Zero);
                total += difference * difference;
            }

            sum = System.Numerics.Vector.Dot(total, System.Numerics.Vector<double>.One);
        }

        for (; j < _d; j++)
        {
            double value = query[queryOffset + j];
            double low = _boxes[offset + j];
            double high = _boxes[offset + _d + j];
            double difference = value < low ? low - value : (value > high ? value - high : 0.0);
            sum += _metric == DistanceMetricType.Manhattan ? difference : difference * difference;
        }

        return sum;
    }

    private int BuildNode(double[] reference, int start, int end, List<double> boxes)
    {
        int index = _nodes.Count;
        _nodes.Add(default);
        var low = new double[_d];
        var high = new double[_d];
        for (int j = 0; j < _d; j++)
        {
            low[j] = double.PositiveInfinity;
            high[j] = double.NegativeInfinity;
        }

        int minRow = int.MaxValue;
        for (int i = start; i < end; i++)
        {
            int row = _rows[i];
            minRow = Math.Min(minRow, row);
            for (int j = 0; j < _d; j++)
            {
                double value = reference[row * _d + j];
                if (value < low[j]) low[j] = value;
                if (value > high[j]) high[j] = value;
            }
        }

        boxes.AddRange(low);
        boxes.AddRange(high);

        int dimension = 0;
        for (int j = 1; j < _d; j++)
        {
            if (high[j] - low[j] > high[dimension] - low[dimension])
            {
                dimension = j;
            }
        }

        bool singlePoint = !(high[dimension] > low[dimension]);
        var node = new Node { Start = start, End = end, Left = -1, Right = -1, MinRow = minRow, SinglePoint = singlePoint };
        if (singlePoint)
        {
            Array.Sort(_rows, start, end - start);
        }
        else if (end - start > LeafSize)
        {
            int middle = start + (end - start) / 2;
            SelectMiddle(reference, dimension, start, end - 1, middle);
            node.Left = BuildNode(reference, start, middle, boxes);
            node.Right = BuildNode(reference, middle, end, boxes);
        }

        _nodes[index] = node;
        return index;
    }

    // Quickselect: afterwards no row before `middle` has a larger coordinate than any row from `middle` on.
    private void SelectMiddle(double[] reference, int dimension, int low, int high, int middle)
    {
        while (low < high)
        {
            double pivot = reference[_rows[low + (high - low) / 2] * _d + dimension];
            int i = low;
            int j = high;
            while (i <= j)
            {
                while (reference[_rows[i] * _d + dimension] < pivot) i++;
                while (reference[_rows[j] * _d + dimension] > pivot) j--;
                if (i <= j)
                {
                    (_rows[i], _rows[j]) = (_rows[j], _rows[i]);
                    i++;
                    j--;
                }
            }

            if (middle <= j)
            {
                high = j;
            }
            else if (middle >= i)
            {
                low = i;
            }
            else
            {
                return;
            }
        }
    }
}
