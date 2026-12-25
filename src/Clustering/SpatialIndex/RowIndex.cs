using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;

namespace AiDotNet.Clustering.SpatialIndex;

/// <summary>
/// Exact radius and nearest-neighbour search over the rows of a matrix: a k-d tree (box bounds), a ball tree (centre
/// and radius bounds) or a scan of every row. All three give the same answer for every metric they accept.
/// </summary>
/// <remarks>
/// <para>
/// The rows are held as <c>double</c>, as scikit-learn's trees hold them, whatever the model's element type. A tree node
/// is split at the median of its widest feature until it holds at most <c>leafSize</c> rows, and the rows are stored in
/// tree order so a leaf is one contiguous scan.
/// </para>
/// <para>
/// A tree only accepts a metric whose bounds it can trust: a k-d tree needs one feature's difference to be at most the
/// distance, a ball tree needs the triangle inequality. Any other combination throws instead of silently missing
/// neighbours.
/// </para>
/// </remarks>
internal sealed class RowIndex
{
    /// <summary>Above this many features a tree visits nearly every row, so Auto scans (scikit-learn's rule).</summary>
    private const int MaxTreeFeatures = 15;

    private readonly RowMetric _metric;
    private readonly int _features;
    private readonly int _leafSize;
    private readonly double[] _rows;
    private readonly int[] _order;
    private readonly List<Node> _nodes = new();
    private double[] _lower = Array.Empty<double>();
    private double[] _upper = Array.Empty<double>();
    private double[] _centers = Array.Empty<double>();

    private RowIndex(double[] rows, int count, int features, RowMetric metric, NeighborAlgorithm algorithm, int leafSize)
    {
        _metric = metric;
        _features = features;
        _leafSize = leafSize;
        Algorithm = algorithm;
        Count = count;
        _order = new int[count];
        for (int i = 0; i < count; i++) _order[i] = i;
        _rows = rows;

        if (algorithm == NeighborAlgorithm.BruteForce || count == 0) return;

        var lower = new List<double>();
        var upper = new List<double>();
        var centers = new List<double>();
        Build(rows, 0, count, lower, upper, centers);
        _lower = lower.ToArray();
        _upper = upper.ToArray();
        _centers = centers.ToArray();

        // Tree order: every leaf's rows are adjacent.
        _rows = new double[rows.Length];
        for (int i = 0; i < count; i++) Array.Copy(rows, _order[i] * features, _rows, i * features, features);
    }

    /// <summary>The search in use, never <see cref="NeighborAlgorithm.Auto"/>.</summary>
    public NeighborAlgorithm Algorithm { get; }

    /// <summary>Number of indexed rows.</summary>
    public int Count { get; }

    /// <summary>
    /// Indexes the rows of <paramref name="data"/>. <see cref="NeighborAlgorithm.Auto"/> follows scikit-learn: a scan
    /// above 15 features, else a k-d tree when the metric allows one, else a ball tree when it allows that, else a scan.
    /// </summary>
    public static RowIndex Create<T>(Matrix<T> data, IDistanceMetric<T>? distanceMetric, NeighborAlgorithm algorithm, int leafSize)
    {
        if (leafSize < 1) throw new ArgumentOutOfRangeException(nameof(leafSize), leafSize, "The leaf size must be at least 1.");
        if (ClusteringTensorOps.ContainsNonFinite(data))
        {
            throw new ArgumentException("Input data contains NaN or Infinity values.", nameof(data));
        }

        var metric = RowMetric.Of(distanceMetric);
        metric.ValidateColumns(data.Columns);
        return new RowIndex(
            RowMetric.ToRowMajor(data), data.Rows, data.Columns, metric, Resolve(algorithm, metric, data.Columns), leafSize);
    }

    private static NeighborAlgorithm Resolve(NeighborAlgorithm algorithm, RowMetric metric, int features)
    {
        switch (algorithm)
        {
            case NeighborAlgorithm.Auto:
                if (features > MaxTreeFeatures || features == 0) return NeighborAlgorithm.BruteForce;
                return metric.BoundsAxes ? NeighborAlgorithm.KDTree
                    : metric.ObeysTriangleInequality ? NeighborAlgorithm.BallTree
                    : NeighborAlgorithm.BruteForce;

            case NeighborAlgorithm.KDTree when !metric.BoundsAxes:
                throw new ArgumentException(
                    $"A k-d tree cannot search by {metric.Name} distance: a difference along one feature does not bound it, "
                    + "so neighbours would be missed. Use Auto, BruteForce"
                    + (metric.ObeysTriangleInequality ? " or BallTree." : "."), nameof(algorithm));

            case NeighborAlgorithm.BallTree when !metric.ObeysTriangleInequality:
                throw new ArgumentException(
                    $"A ball tree cannot search by {metric.Name} distance: it violates the triangle inequality, so "
                    + "neighbours would be missed. Use Auto or BruteForce.", nameof(algorithm));

            case NeighborAlgorithm.KDTree:
            case NeighborAlgorithm.BallTree:
                return features == 0 ? NeighborAlgorithm.BruteForce : algorithm;

            case NeighborAlgorithm.BruteForce:
                return algorithm;

            default:
                throw new ArgumentOutOfRangeException(nameof(algorithm), algorithm, "Unknown neighbour algorithm.");
        }
    }

    /// <summary>Indices of the rows within <paramref name="radius"/> of a query row, in no particular order.</summary>
    public void WithinRadius(double[] queries, int offset, double radius, List<int> found)
        => Search(queries, offset, _metric.ToReduced(radius), radius, found, null);

    /// <summary>
    /// (index, distance) of the rows within <paramref name="radius"/> of a query row, nearest first and by index on
    /// equal distances.
    /// </summary>
    public (int Index, double Distance)[] WithinRadiusSorted(double[] query, double radius)
        => WithinSorted(query, _metric.ToReduced(radius), radius);

    /// <summary><see cref="WithinRadiusSorted"/> for a radius given as its square, which is not rooted and squared back.</summary>
    public (int Index, double Distance)[] WithinSquaredRadiusSorted(double[] query, double squaredRadius)
        => WithinSorted(query, _metric.SquaredToReduced(squaredRadius), Math.Sqrt(squaredRadius));

    private (int Index, double Distance)[] WithinSorted(double[] query, double limit, double radius)
    {
        var found = new List<int>();
        var reduced = new List<double>();
        Search(query, 0, limit, radius, found, reduced);
        return Sorted(found, reduced);
    }

    /// <summary>
    /// For every query row, the indices within <paramref name="radius"/> of it. <paramref name="jobs"/> bounds the
    /// threads as scikit-learn's n_jobs does; a caller's own metric always runs on one thread.
    /// </summary>
    public int[][] WithinRadiusOfAll(double[] queries, double radius, int jobs)
    {
        int count = _features == 0 ? 0 : queries.Length / _features;
        var result = new int[count][];
        var options = new ParallelOptions { MaxDegreeOfParallelism = Threads(jobs) };
        Parallel.For(0, count, options, () => new List<int>(), (i, _, found) =>
        {
            found.Clear();
            WithinRadius(queries, i * _features, radius, found);
            result[i] = found.ToArray();
            return found;
        }, _ => { });
        return result;
    }

    /// <summary>
    /// The nearest row of a query (the lowest index on a tie) when it lies within <paramref name="radius"/>, else -1.
    /// </summary>
    public int NearestWithin(double[] queries, int offset, double radius)
    {
        if (!(radius >= 0.0) || Count == 0) return -1;
        var nearest = Nearest(queries, offset, 1);
        return nearest.ReducedAt(0) <= _metric.ToReduced(radius) ? nearest.IndexAt(0) : -1;
    }

    /// <summary>The k nearest rows of a query, nearest first and by index on equal distances.</summary>
    public (int Index, double Distance)[] NearestSorted(double[] query, int k)
    {
        k = Math.Min(k, Count);
        if (k <= 0) return Array.Empty<(int, double)>();
        var heap = Nearest(query, 0, k);
        var indices = new List<int>(k);
        var reduced = new List<double>(k);
        for (int i = 0; i < heap.Count; i++)
        {
            indices.Add(heap.IndexAt(i));
            reduced.Add(heap.ReducedAt(i));
        }

        return Sorted(indices, reduced);
    }

    /// <summary>
    /// Threads for a job count: positive as given, -1 every processor, -2 all but one, and so on (joblib's rule). A scan
    /// of every row uses every processor when left at 1, as scikit-learn's brute-force search does.
    /// </summary>
    public int Threads(int jobs)
    {
        if (jobs == 0) throw new ArgumentOutOfRangeException(nameof(jobs), jobs, "The number of jobs cannot be 0.");
        if (_metric.IsCustom) return 1;
        if (jobs == 1 && Algorithm == NeighborAlgorithm.BruteForce) return Environment.ProcessorCount;
        return jobs > 0 ? jobs : Math.Max(1, Environment.ProcessorCount + 1 + jobs);
    }

    private (int Index, double Distance)[] Sorted(List<int> indices, List<double> reduced)
    {
        var pairs = new (int Index, double Distance)[indices.Count];
        for (int i = 0; i < pairs.Length; i++) pairs[i] = (indices[i], _metric.FromReduced(reduced[i]));
        Array.Sort(pairs, (a, b) =>
        {
            int order = a.Distance.CompareTo(b.Distance);
            return order != 0 ? order : a.Index.CompareTo(b.Index);
        });
        return pairs;
    }

    private int Build(double[] rows, int start, int end, List<double> lower, List<double> upper, List<double> centers)
    {
        int d = _features;
        int id = _nodes.Count;
        var node = new Node { Start = start, End = end };
        _nodes.Add(node);

        var low = new double[d];
        var high = new double[d];
        for (int c = 0; c < d; c++)
        {
            low[c] = double.PositiveInfinity;
            high[c] = double.NegativeInfinity;
        }

        var sums = new double[d];
        for (int i = start; i < end; i++)
        {
            int row = _order[i] * d;
            for (int c = 0; c < d; c++)
            {
                double value = rows[row + c];
                if (value < low[c]) low[c] = value;
                if (value > high[c]) high[c] = value;
                sums[c] += value;
            }
        }

        if (Algorithm == NeighborAlgorithm.KDTree)
        {
            lower.AddRange(low);
            upper.AddRange(high);
        }
        else
        {
            for (int c = 0; c < d; c++) sums[c] /= end - start;
            for (int i = start; i < end; i++)
            {
                node.Radius = Math.Max(node.Radius, _metric.FromReduced(_metric.Reduced(sums, 0, rows, _order[i] * d, d)));
            }

            centers.AddRange(sums);
        }

        int widest = 0;
        for (int c = 1; c < d; c++)
        {
            if (high[c] - low[c] > high[widest] - low[widest]) widest = c;
        }

        // A node of identical rows cannot be split usefully, however many it holds.
        if (end - start <= _leafSize || !(high[widest] > low[widest])) return id;

        int size = end - start;
        var keys = new double[size];
        var members = new int[size];
        Array.Copy(_order, start, members, 0, size);
        for (int i = 0; i < size; i++) keys[i] = rows[members[i] * d + widest];
        Array.Sort(keys, members);
        Array.Copy(members, 0, _order, start, size);

        int middle = start + size / 2;
        node.Left = Build(rows, start, middle, lower, upper, centers);
        node.Right = Build(rows, middle, end, lower, upper, centers);
        return id;
    }

    /// <summary>
    /// Collects the rows within a radius, and their reduced distances when <paramref name="reduced"/> is given.
    /// </summary>
    private void Search(double[] query, int offset, double limit, double radius, List<int> found, List<double>? reduced)
    {
        // Also false for a NaN radius: nothing is within it.
        if (!(radius >= 0.0) || Count == 0) return;
        if (_nodes.Count == 0) Scan(0, Count, query, offset, limit, found, reduced);
        else SearchNode(0, query, offset, limit, radius, found, reduced);
    }

    private void SearchNode(int id, double[] query, int offset, double limit, double radius, List<int> found, List<double>? reduced)
    {
        var node = _nodes[id];
        bool outside, inside;
        if (Algorithm == NeighborAlgorithm.KDTree)
        {
            _metric.BoxBounds(query, offset, _lower, _upper, id * _features, _features, out double nearest, out double farthest);
            outside = nearest * (1.0 - _metric.Slack) > limit;
            inside = farthest * (1.0 + _metric.Slack) <= limit;
        }
        else
        {
            double toCenter = _metric.FromReduced(_metric.Reduced(query, offset, _centers, id * _features, _features));
            double margin = _metric.Slack * (toCenter + node.Radius);
            outside = toCenter - node.Radius - margin > radius * (1.0 + _metric.Slack);
            inside = toCenter + node.Radius + margin <= radius * (1.0 - _metric.Slack);
        }

        if (outside) return;
        if (inside && reduced is null)
        {
            for (int i = node.Start; i < node.End; i++) found.Add(_order[i]);
            return;
        }

        if (node.Left < 0)
        {
            Scan(node.Start, node.End, query, offset, limit, found, reduced);
            return;
        }

        SearchNode(node.Left, query, offset, limit, radius, found, reduced);
        SearchNode(node.Right, query, offset, limit, radius, found, reduced);
    }

    private void Scan(int start, int end, double[] query, int offset, double limit, List<int> found, List<double>? reduced)
    {
        for (int i = start; i < end; i++)
        {
            double distance = _metric.Reduced(query, offset, _rows, i * _features, _features);
            if (!(distance <= limit)) continue;
            found.Add(_order[i]);
            reduced?.Add(distance);
        }
    }

    private NearestHeap Nearest(double[] query, int offset, int k)
    {
        var heap = new NearestHeap(k);
        if (_nodes.Count == 0) Offer(0, Count, query, offset, heap);
        else NearestInNode(0, LowerBound(0, query, offset), query, offset, heap);
        return heap;
    }

    private void NearestInNode(int id, double bound, double[] query, int offset, NearestHeap heap)
    {
        // An equal bound is still visited: a row at the same distance with a lower index wins the tie.
        if (heap.IsFull && bound > heap.Worst) return;
        var node = _nodes[id];
        if (node.Left < 0)
        {
            Offer(node.Start, node.End, query, offset, heap);
            return;
        }

        double left = LowerBound(node.Left, query, offset);
        double right = LowerBound(node.Right, query, offset);
        if (left <= right)
        {
            NearestInNode(node.Left, left, query, offset, heap);
            NearestInNode(node.Right, right, query, offset, heap);
        }
        else
        {
            NearestInNode(node.Right, right, query, offset, heap);
            NearestInNode(node.Left, left, query, offset, heap);
        }
    }

    /// <summary>A reduced distance no row of the node can be closer than.</summary>
    private double LowerBound(int id, double[] query, int offset)
    {
        if (Algorithm == NeighborAlgorithm.KDTree)
        {
            _metric.BoxBounds(query, offset, _lower, _upper, id * _features, _features, out double nearest, out _);
            return nearest * (1.0 - _metric.Slack);
        }

        double toCenter = _metric.FromReduced(_metric.Reduced(query, offset, _centers, id * _features, _features));
        double radius = _nodes[id].Radius;
        return _metric.ToReduced(Math.Max(0.0, toCenter - radius - _metric.Slack * (toCenter + radius)));
    }

    private void Offer(int start, int end, double[] query, int offset, NearestHeap heap)
    {
        for (int i = start; i < end; i++)
        {
            heap.Offer(_order[i], _metric.Reduced(query, offset, _rows, i * _features, _features));
        }
    }

    /// <summary>The k best (reduced distance, index) pairs seen, the worst on top.</summary>
    private sealed class NearestHeap
    {
        private readonly double[] _reduced;
        private readonly int[] _indices;

        public NearestHeap(int capacity)
        {
            _reduced = new double[capacity];
            _indices = new int[capacity];
        }

        public int Count { get; private set; }

        public bool IsFull => Count == _reduced.Length;

        public double Worst => _reduced[0];

        public int IndexAt(int slot) => _indices[slot];

        public double ReducedAt(int slot) => _reduced[slot];

        public void Offer(int index, double reduced)
        {
            if (!IsFull)
            {
                int slot = Count++;
                while (slot > 0)
                {
                    int parent = (slot - 1) / 2;
                    if (!IsWorse(reduced, index, parent)) break;
                    Move(parent, slot);
                    slot = parent;
                }

                Set(slot, index, reduced);
                return;
            }

            // Not better than the worst kept pair.
            if (reduced > _reduced[0] || (reduced == _reduced[0] && index > _indices[0])) return;

            int hole = 0;
            while (true)
            {
                int child = 2 * hole + 1;
                if (child >= Count) break;
                if (child + 1 < Count && IsWorse(_reduced[child + 1], _indices[child + 1], child)) child++;
                if (IsWorse(reduced, index, child)) break;
                Move(child, hole);
                hole = child;
            }

            Set(hole, index, reduced);
        }

        private bool IsWorse(double reduced, int index, int slot)
            => reduced > _reduced[slot] || (reduced == _reduced[slot] && index > _indices[slot]);

        private void Move(int from, int to) => Set(to, _indices[from], _reduced[from]);

        private void Set(int slot, int index, double reduced)
        {
            _indices[slot] = index;
            _reduced[slot] = reduced;
        }
    }

    private sealed class Node
    {
        public int Start { get; set; }

        public int End { get; set; }

        public int Left { get; set; } = -1;

        public int Right { get; set; } = -1;

        public double Radius { get; set; }
    }
}
