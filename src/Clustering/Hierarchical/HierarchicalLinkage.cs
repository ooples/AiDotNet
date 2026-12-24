using AiDotNet.Clustering.Options;

namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// The merge tree of a hierarchical clustering. Leaves are numbered 0 to n - 1 and merge i creates node n + i.
/// </summary>
internal sealed class LinkageTree
{
    /// <param name="leaves">The number of rows.</param>
    /// <param name="clusters">The number of clusters that merging stops at.</param>
    public LinkageTree(int leaves, int clusters = 1)
    {
        Leaves = leaves;
        int merges = Math.Max(0, leaves - clusters);
        Left = new int[merges];
        Right = new int[merges];
        Distances = new double[merges];
        Sizes = new int[merges];
    }

    public int Leaves { get; }
    public int[] Left { get; }
    public int[] Right { get; }
    public double[] Distances { get; }
    public int[] Sizes { get; }

    /// <summary>The number of clusters left when no merge at or above the distance is made.</summary>
    public int ClustersBelow(double threshold)
    {
        int count = 1;
        foreach (double distance in Distances)
        {
            if (distance >= threshold) count++;
        }

        return Leaves == 0 ? 0 : count;
    }

    /// <summary>
    /// Labels the clusters of a tree without its last merges. Clusters are numbered in the order they were made, single rows
    /// first, as in scikit-learn when it stops early.
    /// </summary>
    public static int[] CutForest(IReadOnlyList<int> left, IReadOnlyList<int> right, int leaves, int clusters)
    {
        int nodes = 2 * leaves - clusters;
        var top = new int[nodes];
        for (int node = nodes - 1; node >= 0; node--)
        {
            // Parents come after their children, so the top of each node is known when its children are reached.
            if (top[node] == 0) top[node] = node + 1;
            if (node < leaves) continue;
            top[left[node - leaves]] = top[right[node - leaves]] = top[node];
        }

        int[] order = top.Take(leaves).Distinct().OrderBy(node => node).ToArray();
        return top.Take(leaves).Select(node => Array.BinarySearch(order, node)).ToArray();
    }

    /// <summary>
    /// Cuts a complete tree into clusters by undoing its last merges. The label of a cluster is its position in the heap of open
    /// nodes, as in scikit-learn, so labels have the same numbers and not only the same partition.
    /// </summary>
    public static int[] Cut(IReadOnlyList<int> left, IReadOnlyList<int> right, int leaves, int clusters)
    {
        var labels = new int[leaves];
        if (clusters <= 1 || left.Count == 0) return labels;

        // The heap holds negated node numbers: the node created last is the next one to open.
        var open = new BinaryHeap<int>((a, b) => a < b);
        open.Push(-(leaves + left.Count - 1));
        for (int i = 1; i < clusters; i++)
        {
            int merge = -open.Peek() - leaves;
            open.Push(-left[merge]);
            open.PushPop(-right[merge]);
        }

        var pending = new Stack<int>();
        for (int label = 0; label < open.Count; label++)
        {
            pending.Push(-open[label]);
            while (pending.Count > 0)
            {
                int node = pending.Pop();
                if (node < leaves)
                {
                    labels[node] = label;
                    continue;
                }

                pending.Push(left[node - leaves]);
                pending.Push(right[node - leaves]);
            }
        }

        return labels;
    }
}

/// <summary>A binary heap with the element order of Python's heapq, on which ties between merges depend.</summary>
internal sealed class BinaryHeap<TItem>
{
    private readonly List<TItem> _items = new();
    private readonly Func<TItem, TItem, bool> _less;

    public BinaryHeap(Func<TItem, TItem, bool> less) => _less = less;

    public BinaryHeap(IEnumerable<TItem> items, Func<TItem, TItem, bool> less)
        : this(less)
    {
        _items.AddRange(items);
        for (int i = _items.Count / 2 - 1; i >= 0; i--) Sink(i);
    }

    public int Count => _items.Count;

    public TItem this[int index] => _items[index];

    public TItem Peek() => _items[0];

    public void Push(TItem item)
    {
        _items.Add(item);
        Rise(0, _items.Count - 1);
    }

    /// <summary>Adds an item and removes the smallest.</summary>
    public void PushPop(TItem item)
    {
        if (_items.Count == 0 || !_less(_items[0], item)) return;
        _items[0] = item;
        Sink(0);
    }

    public TItem Pop()
    {
        var last = _items[_items.Count - 1];
        _items.RemoveAt(_items.Count - 1);
        if (_items.Count == 0) return last;
        var smallest = _items[0];
        _items[0] = last;
        Sink(0);
        return smallest;
    }

    private void Rise(int start, int position)
    {
        var item = _items[position];
        while (position > start)
        {
            int parent = (position - 1) >> 1;
            if (!_less(item, _items[parent])) break;
            _items[position] = _items[parent];
            position = parent;
        }

        _items[position] = item;
    }

    // Moves the hole to a leaf first and then lets the item rise, as heapq does.
    private void Sink(int position)
    {
        int start = position, end = _items.Count;
        var item = _items[position];
        for (int child = 2 * position + 1; child < end; child = 2 * position + 1)
        {
            if (child + 1 < end && !_less(_items[child], _items[child + 1])) child++;
            _items[position] = _items[child];
            position = child;
        }

        _items[position] = item;
        Rise(start, position);
    }
}

/// <summary>
/// Builds merge trees. Without a neighbor graph it uses the algorithms of SciPy's linkage: the nearest-neighbor chain
/// for Ward, complete, average and weighted linkage, a minimum spanning tree for single linkage, and a search for the
/// closest pair for centroid and median linkage, whose distances are not monotonic. All take time proportional to the
/// square of the number of rows. With a graph it follows scikit-learn and merges only connected clusters.
/// </summary>
internal static class HierarchicalLinkage
{
    private const string NoDistance = "The distances between the rows contain NaN or only infinite values.";

    /// <summary>The position of the pair (i, j), i less than j, in a condensed distance array.</summary>
    public static int Index(int n, int i, int j) => checked((int)((long)n * i - (long)i * (i + 1) / 2 + (j - i - 1)));

    public static int CondensedLength(int n)
    {
        long length = (long)n * (n - 1) / 2;
        if (length > 0x7FFFFFC7)
        {
            throw new ArgumentException(
                $"Hierarchical clustering of {n} rows needs {length} pairwise distances, more than an array can hold. "
                + "Use single linkage, a connectivity graph or fewer rows.");
        }

        return (int)length;
    }

    public static double[] CondensedEuclidean(double[] rows, int n, int columns)
    {
        var result = new double[CondensedLength(n)];
        int at = 0;
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++) result[at++] = Euclidean(rows, columns, i, j);
        }

        return result;
    }

    public static double Euclidean(double[] rows, int columns, int i, int j)
    {
        double sum = 0;
        int a = i * columns, b = j * columns;
        for (int k = 0; k < columns; k++)
        {
            double difference = rows[a + k] - rows[b + k];
            sum += difference * difference;
        }

        return Math.Sqrt(sum);
    }

    /// <summary>Builds the tree from condensed distances, which are overwritten.</summary>
    public static LinkageTree Build(double[] distances, int n, LinkageMethod method) => method switch
    {
        LinkageMethod.Single => SpanningTree(n, (row, target) =>
        {
            for (int i = 0; i < n; i++) target[i] = i == row ? 0 : distances[i < row ? Index(n, i, row) : Index(n, row, i)];
        }, smallerFirst: true),
        LinkageMethod.Centroid or LinkageMethod.Median => ClosestPairs(distances, n, method),
        LinkageMethod.Ward or LinkageMethod.Complete or LinkageMethod.Average or LinkageMethod.Weighted
            => NeighborChain(distances, n, method),
        _ => throw new ArgumentOutOfRangeException(nameof(method), method, "Unknown linkage method.")
    };

    /// <summary>Single linkage from a minimum spanning tree (Prim), which needs one row of distances at a time.</summary>
    public static LinkageTree SpanningTree(int n, Action<int, double[]> distances, bool smallerFirst)
    {
        var row = new double[n];
        var nearest = new double[n];
        var inTree = new bool[n];
        for (int i = 0; i < n; i++) nearest[i] = double.PositiveInfinity;
        var edges = new List<(int A, int B, double Distance)>(Math.Max(0, n - 1));
        int current = 0;
        for (int k = 0; k < n - 1; k++)
        {
            BuildCancellation.ThrowIfRequested();
            inTree[current] = true;
            distances(current, row);
            double smallest = double.PositiveInfinity;
            int next = -1;
            for (int j = 0; j < n; j++)
            {
                if (inTree[j]) continue;
                if (row[j] < nearest[j]) nearest[j] = row[j];
                if (next < 0 || nearest[j] < smallest)
                {
                    smallest = nearest[j];
                    next = j;
                }
            }

            edges.Add((current, next, smallest));
            current = next;
        }

        return FromEdges(edges, n, smallerFirst);
    }

    private static LinkageTree NeighborChain(double[] distances, int n, LinkageMethod method)
    {
        var sizes = new int[n];
        for (int i = 0; i < n; i++) sizes[i] = 1;
        var chain = new int[n];
        int length = 0;
        var edges = new List<(int A, int B, double Distance)>(Math.Max(0, n - 1));

        for (int k = 0; k < n - 1; k++)
        {
            BuildCancellation.ThrowIfRequested();
            if (length == 0)
            {
                while (sizes[chain[0]] == 0) chain[0]++;
                length = 1;
            }

            int x, y;
            double smallest;
            while (true)
            {
                // Preferring the previous element of the chain on a tie avoids going round in circles.
                x = chain[length - 1];
                y = length > 1 ? chain[length - 2] : -1;
                smallest = y >= 0 ? distances[x < y ? Index(n, x, y) : Index(n, y, x)] : double.PositiveInfinity;
                NearestTo(distances, sizes, n, x, ref y, ref smallest);
                if (length > 1 && y == chain[length - 2]) break;
                chain[length++] = y;
            }

            length -= 2;
            if (length == 0) chain[0] = 0;
            if (x > y) (x, y) = (y, x);
            edges.Add((x, y, smallest));
            Merge(distances, sizes, n, x, y, smallest, method);
        }

        return FromEdges(edges, n, smallerFirst: true);
    }

    private static void NearestTo(double[] distances, int[] sizes, int n, int x, ref int nearest, ref double smallest)
    {
        int at = x - 1;
        for (int i = 0; i < x; i++)
        {
            if (sizes[i] != 0 && distances[at] < smallest)
            {
                smallest = distances[at];
                nearest = i;
            }

            at += n - i - 2;
        }

        if (x < n - 1)
        {
            at = Index(n, x, x + 1);
            for (int i = x + 1; i < n; i++, at++)
            {
                if (sizes[i] != 0 && distances[at] < smallest)
                {
                    smallest = distances[at];
                    nearest = i;
                }
            }
        }

        if (nearest < 0) throw new ArgumentException(NoDistance);
    }

    // Cluster x joins y; x is less than y and is empty afterwards.
    private static void Merge(double[] distances, int[] sizes, int n, int x, int y, double merged, LinkageMethod method)
    {
        int sizeX = sizes[x], sizeY = sizes[y];
        sizes[x] = 0;
        sizes[y] = sizeX + sizeY;
        for (int i = 0; i < n; i++)
        {
            if (sizes[i] == 0 || i == y) continue;
            int toX = i < x ? Index(n, i, x) : Index(n, x, i);
            int toY = i < y ? Index(n, i, y) : Index(n, y, i);
            distances[toY] = Updated(method, distances[toX], distances[toY], merged, sizeX, sizeY, sizes[i]);
        }
    }

    // The Lance-Williams formulas. Ward, centroid and median hold for squared distances.
    private static double Updated(LinkageMethod method, double toX, double toY, double merged, double x, double y, double i)
    {
        switch (method)
        {
            case LinkageMethod.Complete:
                return Math.Max(toX, toY);
            case LinkageMethod.Average:
                return (x * toX + y * toY) / (x + y);
            case LinkageMethod.Weighted:
                return 0.5 * (toX + toY);
            case LinkageMethod.Ward:
                double total = 1.0 / (x + y + i);
                return Root((i + x) * total * toX * toX + (i + y) * total * toY * toY - i * total * merged * merged);
            case LinkageMethod.Centroid:
                return Root((x * toX * toX + y * toY * toY - x * y * merged * merged / (x + y)) / (x + y));
            default:
                return Root(0.5 * (toX * toX + toY * toY) - 0.25 * merged * merged);
        }
    }

    // Rounding can make the square of a zero distance slightly negative.
    private static double Root(double square) => double.IsNaN(square) ? square : Math.Sqrt(Math.Max(0, square));

    /// <summary>The keys of an array of values, smallest value first, with SciPy's order of equal values.</summary>
    private sealed class KeyedHeap
    {
        private readonly double[] _values;
        private readonly int[] _keys;
        private readonly int[] _positions;
        private int _count;

        public KeyedHeap(double[] values, int count)
        {
            _values = values;
            _count = count;
            _keys = Enumerable.Range(0, count).ToArray();
            _positions = Enumerable.Range(0, count).ToArray();
            for (int i = count / 2 - 1; i >= 0; i--) Sink(i);
        }

        public int MinKey => _keys[0];

        public void RemoveMin()
        {
            Swap(0, --_count);
            Sink(0);
        }

        /// <summary>Restores the order after the value of a key changed.</summary>
        public void Changed(int key)
        {
            int position = _positions[key];
            while (position > 0 && _values[_keys[(position - 1) >> 1]] > _values[key])
            {
                Swap(position, (position - 1) >> 1);
                position = (position - 1) >> 1;
            }

            Sink(position);
        }

        private void Sink(int position)
        {
            for (int child = 2 * position + 1; child < _count; child = 2 * position + 1)
            {
                if (child + 1 < _count && _values[_keys[child + 1]] < _values[_keys[child]]) child++;
                if (!(_values[_keys[position]] > _values[_keys[child]])) return;
                Swap(position, child);
                position = child;
            }
        }

        private void Swap(int a, int b)
        {
            (_keys[a], _keys[b]) = (_keys[b], _keys[a]);
            _positions[_keys[a]] = a;
            _positions[_keys[b]] = b;
        }
    }

    /// <summary>
    /// Merges the closest pair until one cluster is left. Each cluster keeps its nearest later cluster as a lower bound
    /// that is checked when it comes up (Muellner's generic algorithm).
    /// </summary>
    private static LinkageTree ClosestPairs(double[] distances, int n, LinkageMethod method)
    {
        var tree = new LinkageTree(n);
        if (n < 2) return tree;
        var sizes = new int[n];
        var ids = new int[n];
        var neighbor = new int[n];
        var bound = new double[n];
        for (int i = 0; i < n; i++)
        {
            sizes[i] = 1;
            ids[i] = i;
        }

        for (int i = 0; i < n; i++) FindNext(distances, sizes, n, i, neighbor, bound);

        var heap = new KeyedHeap(bound, n - 1);
        for (int k = 0; k < n - 1; k++)
        {
            BuildCancellation.ThrowIfRequested();
            int x = heap.MinKey;
            while (neighbor[x] < 0 || bound[x] != distances[Index(n, x, neighbor[x])])
            {
                if (double.IsInfinity(bound[x])) throw new ArgumentException(NoDistance);
                FindNext(distances, sizes, n, x, neighbor, bound);
                heap.Changed(x);
                x = heap.MinKey;
            }

            heap.RemoveMin();
            int y = neighbor[x];
            double merged = bound[x];
            tree.Left[k] = Math.Min(ids[x], ids[y]);
            tree.Right[k] = Math.Max(ids[x], ids[y]);
            tree.Distances[k] = merged;
            tree.Sizes[k] = sizes[x] + sizes[y];
            Merge(distances, sizes, n, x, y, merged, method);
            ids[y] = n + k;

            for (int i = 0; i < x; i++)
            {
                if (sizes[i] != 0 && neighbor[i] == x) neighbor[i] = y;
            }

            for (int i = 0; i < y; i++)
            {
                if (sizes[i] == 0) continue;
                double distance = distances[Index(n, i, y)];
                if (!(distance < bound[i])) continue;
                neighbor[i] = y;
                bound[i] = distance;
                heap.Changed(i);
            }

            if (y == n - 1) continue;
            FindNext(distances, sizes, n, y, neighbor, bound);
            heap.Changed(y);
        }

        return tree;
    }

    private static void FindNext(double[] distances, int[] sizes, int n, int x, int[] neighbor, double[] bound)
    {
        neighbor[x] = -1;
        bound[x] = double.PositiveInfinity;
        if (x >= n - 1) return;
        int at = Index(n, x, x + 1);
        for (int i = x + 1; i < n; i++, at++)
        {
            if (sizes[i] == 0 || !(distances[at] < bound[x])) continue;
            bound[x] = distances[at];
            neighbor[x] = i;
        }
    }

    // Sorts merges by distance, keeping their order on ties, and numbers the clusters they join.
    private static LinkageTree FromEdges(List<(int A, int B, double Distance)> edges, int n, bool smallerFirst)
    {
        var tree = new LinkageTree(n, n - edges.Count);
        var parent = new int[Math.Max(1, 2 * n - 1)];
        var sizes = new int[parent.Length];
        for (int i = 0; i < parent.Length; i++)
        {
            parent[i] = i;
            sizes[i] = 1;
        }

        int k = 0;
        foreach (var (a, b, distance) in edges.OrderBy(edge => edge.Distance))
        {
            int left = Find(parent, a), right = Find(parent, b), node = n + k;
            if (smallerFirst && left > right) (left, right) = (right, left);
            parent[left] = node;
            parent[right] = node;
            sizes[node] = sizes[left] + sizes[right];
            tree.Left[k] = left;
            tree.Right[k] = right;
            tree.Distances[k] = distance;
            tree.Sizes[k] = sizes[node];
            k++;
        }

        return tree;
    }

    private static int Find(int[] parent, int node)
    {
        while (parent[node] != node)
        {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }

        return node;
    }

    /// <summary>
    /// Builds the tree while merging only clusters that the graph connects. Groups the graph leaves separate are first
    /// joined through their closest rows, as in scikit-learn, so that the tree is complete.
    /// </summary>
    /// <param name="rows">The rows, one after the other.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="columns">The number of columns.</param>
    /// <param name="neighbors">The neighbors of each row, in both directions. Links between groups are added.</param>
    /// <param name="method">Ward, complete, average or single linkage.</param>
    /// <param name="distance">The distance between two rows.</param>
    /// <param name="clusters">Merging stops at this many clusters; 1 for a complete tree.</param>
    /// <param name="groups">The number of groups before they were joined.</param>
    public static LinkageTree BuildConnected(
        double[] rows, int n, int columns, SortedSet<int>[] neighbors, LinkageMethod method, Func<int, int, double> distance,
        int clusters, out int groups)
    {
        groups = JoinGroups(neighbors, n, distance);
        return method switch
        {
            LinkageMethod.Ward => ConnectedWard(rows, n, columns, neighbors, clusters),
            LinkageMethod.Single => ConnectedSingle(n, neighbors, distance, clusters),
            LinkageMethod.Complete or LinkageMethod.Average => ConnectedPairs(n, neighbors, method, distance, clusters),
            _ => throw new ArgumentException($"{method} linkage does not work with a connectivity graph.", nameof(method))
        };
    }

    private static int JoinGroups(SortedSet<int>[] neighbors, int n, Func<int, int, double> distance)
    {
        var seen = new bool[n];
        var groups = new List<List<int>>();
        for (int i = 0; i < n; i++)
        {
            if (seen[i]) continue;
            var group = new List<int> { i };
            seen[i] = true;
            for (int at = 0; at < group.Count; at++)
            {
                foreach (int next in neighbors[group[at]])
                {
                    if (seen[next]) continue;
                    seen[next] = true;
                    group.Add(next);
                }
            }

            group.Sort();
            groups.Add(group);
        }

        for (int i = 1; i < groups.Count; i++)
        {
            for (int j = 0; j < i; j++)
            {
                double smallest = double.PositiveInfinity;
                int a = groups[i][0], b = groups[j][0];
                foreach (int row in groups[i])
                {
                    foreach (int other in groups[j])
                    {
                        double candidate = distance(row, other);
                        if (!(candidate < smallest)) continue;
                        smallest = candidate;
                        (a, b) = (row, other);
                    }
                }

                neighbors[a].Add(b);
                neighbors[b].Add(a);
            }
        }

        return groups.Count;
    }

    private static LinkageTree ConnectedWard(double[] rows, int n, int columns, SortedSet<int>[] neighbors, int clusters)
    {
        int nodes = 2 * n - clusters;
        var tree = new LinkageTree(n, clusters);
        var weight = new double[nodes];
        var sums = new double[nodes][];
        var linked = new List<int>[nodes];
        var parent = new int[nodes];
        for (int i = 0; i < nodes; i++) parent[i] = i;
        for (int i = 0; i < n; i++)
        {
            weight[i] = 1;
            sums[i] = new ArraySegment<double>(rows, i * columns, columns).ToArray();
            linked[i] = neighbors[i].ToList();
        }

        // The increase in within-cluster variance when a and b merge.
        double Increase(int a, int b)
        {
            double sum = 0;
            double[] left = sums[a], right = sums[b];
            for (int c = 0; c < columns; c++)
            {
                double difference = left[c] / weight[a] - right[c] / weight[b];
                sum += difference * difference;
            }

            return sum * (weight[a] * weight[b] / (weight[a] + weight[b]));
        }

        var start = new List<(double Cost, int A, int B)>();
        for (int i = 0; i < n; i++)
        {
            foreach (int j in neighbors[i])
            {
                if (j < i) start.Add((Increase(i, j), i, j));
            }
        }

        var heap = new BinaryHeap<(double Cost, int A, int B)>(start, (p, q) =>
            p.Cost != q.Cost ? p.Cost < q.Cost : p.A != q.A ? p.A < q.A : p.B < q.B);
        var visited = new int[nodes];
        for (int k = n; k < nodes; k++)
        {
            var (cost, a, b) = NextOpen(heap, parent, edge => (edge.A, edge.B));
            parent[a] = parent[b] = k;
            tree.Left[k - n] = b;
            tree.Right[k - n] = a;
            // Twice the increase under the root is the height SciPy gives a merge.
            tree.Distances[k - n] = Math.Sqrt(2 * cost);
            weight[k] = weight[a] + weight[b];
            tree.Sizes[k - n] = (int)weight[k];
            sums[k] = new double[columns];
            for (int c = 0; c < columns; c++) sums[k][c] = sums[a][c] + sums[b][c];

            var open = new List<int>();
            visited[k] = k;
            foreach (int node in linked[a].Concat(linked[b]))
            {
                int root = Find(parent, node);
                if (visited[root] == k) continue;
                visited[root] = k;
                open.Add(root);
            }

            linked[k] = open;
            linked[a] = linked[b] = new List<int>();
            sums[a] = sums[b] = Array.Empty<double>();
            foreach (int other in open)
            {
                linked[other].Add(k);
                heap.Push((Increase(k, other), k, other));
            }
        }

        return tree;
    }

    private static TEdge NextOpen<TEdge>(BinaryHeap<TEdge> heap, int[] parent, Func<TEdge, (int A, int B)> ends)
    {
        while (heap.Count > 0)
        {
            var edge = heap.Pop();
            var (a, b) = ends(edge);
            if (parent[a] == a && parent[b] == b) return edge;
        }

        throw new ArgumentException("The distances between the rows contain NaN.");
    }

    private static LinkageTree ConnectedPairs(
        int n, SortedSet<int>[] neighbors, LinkageMethod method, Func<int, int, double> distance, int clusters)
    {
        int nodes = 2 * n - clusters;
        var tree = new LinkageTree(n, clusters);
        var parent = new int[nodes];
        var sizes = new int[nodes];
        // Sorted by node: a new cluster always has the highest number, so its links go to the end of each list.
        var linked = new List<(int Node, double Weight)>[nodes];
        for (int i = 0; i < nodes; i++) parent[i] = i;
        var start = new List<(double Weight, int A, int B)>();
        for (int i = 0; i < n; i++)
        {
            sizes[i] = 1;
            linked[i] = new List<(int Node, double Weight)>(neighbors[i].Count);
            foreach (int j in neighbors[i])
            {
                double weight = distance(Math.Min(i, j), Math.Max(i, j));
                linked[i].Add((j, weight));
                if (j < i) start.Add((weight, i, j));
            }
        }

        var heap = new BinaryHeap<(double Weight, int A, int B)>(start, (p, q) => p.Weight < q.Weight);
        for (int k = n; k < nodes; k++)
        {
            var (height, a, b) = NextOpen(heap, parent, edge => (edge.A, edge.B));
            parent[a] = parent[b] = k;
            tree.Left[k - n] = b;
            tree.Right[k - n] = a;
            tree.Distances[k - n] = height;
            sizes[k] = sizes[a] + sizes[b];
            tree.Sizes[k - n] = sizes[k];

            var joined = JoinLinks(linked[a], linked[b], parent, method, sizes[a], sizes[b]);
            linked[k] = joined;
            linked[a] = linked[b] = new List<(int Node, double Weight)>();
            foreach (var (node, weight) in joined)
            {
                linked[node].Add((k, weight));
                heap.Push((weight, k, node));
            }
        }

        return tree;
    }

    // The links of two merged clusters to those still open. A cluster linked to only one of the two keeps that distance.
    private static List<(int Node, double Weight)> JoinLinks(
        List<(int Node, double Weight)> first, List<(int Node, double Weight)> second, int[] parent, LinkageMethod method,
        int firstSize, int secondSize)
    {
        var joined = new List<(int Node, double Weight)>(first.Count + second.Count);
        for (int i = 0, j = 0; i < first.Count || j < second.Count;)
        {
            int left = i < first.Count ? first[i].Node : int.MaxValue, right = j < second.Count ? second[j].Node : int.MaxValue;
            int node = Math.Min(left, right);
            double weight;
            if (left == right)
            {
                double one = first[i].Weight, other = second[j].Weight;
                weight = method == LinkageMethod.Complete ? Math.Max(one, other)
                    : (firstSize * one + secondSize * other) / (firstSize + secondSize);
            }
            else
            {
                weight = left < right ? first[i].Weight : second[j].Weight;
            }

            if (left == node) i++;
            if (right == node) j++;
            if (parent[node] == node) joined.Add((node, weight));
        }

        return joined;
    }

    private static LinkageTree ConnectedSingle(int n, SortedSet<int>[] neighbors, Func<int, int, double> distance, int clusters)
    {
        var candidates = new List<(int A, int B, double Distance)>();
        for (int i = 0; i < n; i++)
        {
            foreach (int j in neighbors[i])
            {
                if (j > i) candidates.Add((i, j, distance(i, j)));
            }
        }

        // A minimum spanning tree of the graph (Kruskal).
        var parent = new int[n];
        for (int i = 0; i < n; i++) parent[i] = i;
        var edges = new List<(int A, int B, double Distance)>(Math.Max(0, n - 1));
        foreach (var edge in candidates.OrderBy(edge => edge.Distance))
        {
            if (edges.Count == n - clusters) break;
            int a = Find(parent, edge.A), b = Find(parent, edge.B);
            if (a == b) continue;
            parent[a] = b;
            edges.Add(edge);
        }

        return FromEdges(edges, n, smallerFirst: false);
    }
}
