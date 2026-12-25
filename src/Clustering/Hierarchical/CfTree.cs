namespace AiDotNet.Clustering.Hierarchical;

/// <summary>The CF tree of scikit-learn's Birch (insert_cf_subcluster and _split_node).</summary>
internal sealed class CfTree
{
    private readonly double _threshold;
    private readonly int _branchingFactor;
    private readonly int _d;
    private readonly CfNode _dummyLeaf = new CfNode(true);
    private CfNode _root = new CfNode(true);

    public CfTree(double threshold, int branchingFactor, int d)
    {
        _threshold = threshold;
        _branchingFactor = branchingFactor;
        _d = d;
        _dummyLeaf.NextLeaf = _root;
        _root.PreviousLeaf = _dummyLeaf;
    }

    public void Insert(double[] point)
    {
        if (!InsertInto(_root, new Subcluster(point))) return;

        var (first, second) = Split(_root);
        _root = new CfNode(false);
        _root.Subclusters.Add(first);
        _root.Subclusters.Add(second);
    }

    public List<Subcluster> LeafSubclusters()
    {
        var result = new List<Subcluster>();
        for (var leaf = _dummyLeaf.NextLeaf; leaf is not null; leaf = leaf.NextLeaf) result.AddRange(leaf.Subclusters);
        return result;
    }

    /// <summary>Inserts the subcluster under <paramref name="node"/>; true when the node now needs splitting.</summary>
    private bool InsertInto(CfNode node, Subcluster subcluster)
    {
        if (node.Subclusters.Count == 0)
        {
            node.Subclusters.Add(subcluster);
            return false;
        }

        // Closest subcluster by |c|^2 - 2 c.x (first on ties)
        int closest = 0;
        double best = double.PositiveInfinity;
        for (int i = 0; i < node.Subclusters.Count; i++)
        {
            var candidate = node.Subclusters[i];
            double score = -2.0 * Subcluster.Dot(candidate.Centroid, subcluster.Centroid) + candidate.SquaredNorm;
            if (score < best)
            {
                best = score;
                closest = i;
            }
        }

        var target = node.Subclusters[closest];
        if (target.Child is not null)
        {
            if (!InsertInto(target.Child, subcluster))
            {
                target.Update(subcluster);
                return false;
            }

            var (first, second) = Split(target.Child);
            node.Subclusters[closest] = first;
            node.Subclusters.Add(second);
            return node.Subclusters.Count > _branchingFactor;
        }

        if (target.TryMerge(subcluster, _threshold)) return false;

        node.Subclusters.Add(subcluster);
        return node.Subclusters.Count > _branchingFactor;
    }

    /// <summary>
    /// Splits a node around its two farthest subclusters: a subcluster strictly closer to
    /// the first one goes there, any other to the second.
    /// </summary>
    private (Subcluster First, Subcluster Second) Split(CfNode node)
    {
        var first = new Subcluster(_d) { Child = new CfNode(node.IsLeaf) };
        var second = new Subcluster(_d) { Child = new CfNode(node.IsLeaf) };
        var firstNode = first.Child;
        var secondNode = second.Child;
        if (node.IsLeaf)
        {
            if (node.PreviousLeaf is not null) node.PreviousLeaf.NextLeaf = firstNode;
            firstNode.PreviousLeaf = node.PreviousLeaf;
            firstNode.NextLeaf = secondNode;
            secondNode.PreviousLeaf = firstNode;
            secondNode.NextLeaf = node.NextLeaf;
            if (node.NextLeaf is not null) node.NextLeaf.PreviousLeaf = secondNode;
        }

        // Squared distances |a|^2 + |b|^2 - 2 a.b, clipped at zero with a zero diagonal (first maximum, row-major)
        int count = node.Subclusters.Count;
        var distance = new double[count, count];
        int seedA = 0, seedB = 0;
        double farthest = double.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            for (int j = i; j < count; j++)
            {
                var a = node.Subclusters[i];
                var b = node.Subclusters[j];
                double value = i == j ? 0.0 : Math.Max(0.0, a.SquaredNorm - 2.0 * Subcluster.Dot(a.Centroid, b.Centroid) + b.SquaredNorm);
                distance[i, j] = distance[j, i] = value;
                if (value > farthest)
                {
                    farthest = value;
                    seedA = i;
                    seedB = j;
                }
            }
        }

        for (int i = 0; i < count; i++)
        {
            bool toFirst = i == seedA || distance[seedA, i] < distance[seedB, i];
            (toFirst ? firstNode : secondNode).Subclusters.Add(node.Subclusters[i]);
            (toFirst ? first : second).Update(node.Subclusters[i]);
        }

        return (first, second);
    }

    /// <summary>The tree as plain arrays, for a saved model.</summary>
    public State ToState()
    {
        var nodes = new List<CfNode>();
        void Visit(CfNode node)
        {
            nodes.Add(node);
            foreach (var subcluster in node.Subclusters)
            {
                if (subcluster.Child is { } child) Visit(child);
            }
        }

        Visit(_root);
        var numbers = new Dictionary<CfNode, int>();
        for (int i = 0; i < nodes.Count; i++) numbers[nodes[i]] = i;
        var leaves = new List<int>();
        for (var leaf = _dummyLeaf.NextLeaf; leaf is not null; leaf = leaf.NextLeaf) leaves.Add(numbers[leaf]);
        var all = nodes.SelectMany(node => node.Subclusters).ToArray();
        return new State
        {
            Columns = _d,
            Threshold = _threshold,
            BranchingFactor = _branchingFactor,
            NodeSizes = nodes.Select(node => node.Subclusters.Count).ToArray(),
            Leaves = leaves.ToArray(),
            Children = all.Select(subcluster => subcluster.Child is { } child ? numbers[child] : -1).ToArray(),
            Counts = all.Select(subcluster => subcluster.Count).ToArray(),
            LinearSums = all.SelectMany(subcluster => subcluster.LinearSum).ToArray(),
            SquaredSums = all.Select(subcluster => subcluster.SquaredSum).ToArray(),
            Centroids = all.SelectMany(subcluster => subcluster.Centroid).ToArray()
        };
    }

    /// <summary>Rebuilds a saved tree.</summary>
    public static CfTree FromState(State state)
    {
        int d = state.Columns;
        var tree = new CfTree(state.Threshold, state.BranchingFactor, d);
        var isLeaf = new bool[state.NodeSizes.Length];
        foreach (int leaf in state.Leaves) isLeaf[leaf] = true;
        var nodes = isLeaf.Select(leaf => new CfNode(leaf)).ToArray();
        for (int i = 0, at = 0; i < nodes.Length; i++)
        {
            for (int end = at + state.NodeSizes[i]; at < end; at++)
            {
                nodes[i].Subclusters.Add(new Subcluster(
                    state.Counts[at], new ArraySegment<double>(state.LinearSums, at * d, d).ToArray(), state.SquaredSums[at],
                    new ArraySegment<double>(state.Centroids, at * d, d).ToArray())
                {
                    Child = state.Children[at] < 0 ? null : nodes[state.Children[at]]
                });
            }
        }

        tree._root = nodes[0];
        var previous = tree._dummyLeaf;
        foreach (int leaf in state.Leaves)
        {
            previous.NextLeaf = nodes[leaf];
            nodes[leaf].PreviousLeaf = previous;
            previous = nodes[leaf];
        }

        return tree;
    }

    /// <summary>A tree as arrays. Nodes are numbered from the root; subclusters follow node after node.</summary>
    internal sealed class State
    {
        public int Columns { get; set; }

        public double Threshold { get; set; }

        public int BranchingFactor { get; set; }

        public int[] NodeSizes { get; set; } = Array.Empty<int>();

        /// <summary>The numbers of the leaves, from left to right.</summary>
        public int[] Leaves { get; set; } = Array.Empty<int>();

        /// <summary>The node below each subcluster, or -1.</summary>
        public int[] Children { get; set; } = Array.Empty<int>();

        public int[] Counts { get; set; } = Array.Empty<int>();

        public double[] LinearSums { get; set; } = Array.Empty<double>();

        public double[] SquaredSums { get; set; } = Array.Empty<double>();

        public double[] Centroids { get; set; } = Array.Empty<double>();
    }

    /// <summary>A subcluster of the CF tree: its point count, linear sum and squared sum, and its child node.</summary>
    internal sealed class Subcluster
    {
        public Subcluster(int d)
        {
            LinearSum = new double[d];
            Centroid = new double[d];
        }

        public Subcluster(double[] point)
        {
            Count = 1;
            LinearSum = (double[])point.Clone();
            Centroid = (double[])point.Clone();
            SquaredSum = SquaredNorm = Dot(point, point);
        }

        public Subcluster(int count, double[] linearSum, double squaredSum, double[] centroid)
        {
            Count = count;
            LinearSum = linearSum;
            SquaredSum = squaredSum;
            Centroid = centroid;
            SquaredNorm = Dot(centroid, centroid);
        }

        public int Count { get; private set; }

        public double[] LinearSum { get; private set; }

        public double SquaredSum { get; private set; }

        public double[] Centroid { get; private set; }

        public double SquaredNorm { get; private set; }

        public CfNode? Child { get; set; }

        public void Update(Subcluster other)
        {
            Count += other.Count;
            for (int j = 0; j < LinearSum.Length; j++) LinearSum[j] += other.LinearSum[j];
            SquaredSum += other.SquaredSum;
            Centroid = LinearSum.Select(v => v / Count).ToArray();
            SquaredNorm = Dot(Centroid, Centroid);
        }

        /// <summary>Absorbs <paramref name="nominee"/> when the merged radius is at most the threshold.</summary>
        public bool TryMerge(Subcluster nominee, double threshold)
        {
            double squaredSum = SquaredSum + nominee.SquaredSum;
            var linearSum = LinearSum.Zip(nominee.LinearSum, (a, b) => a + b).ToArray();
            int count = Count + nominee.Count;
            var centroid = linearSum.Select(v => (1.0 / count) * v).ToArray();
            double squaredNorm = Dot(centroid, centroid);
            if (squaredSum / count - squaredNorm > threshold * threshold) return false;

            (Count, LinearSum, SquaredSum, Centroid, SquaredNorm) = (count, linearSum, squaredSum, centroid, squaredNorm);
            return true;
        }

        public static double Dot(double[] a, double[] b)
        {
            double sum = 0;
            for (int j = 0; j < a.Length; j++) sum += a[j] * b[j];
            return sum;
        }
    }

    /// <summary>A CF-tree node; leaves are chained left to right.</summary>
    internal sealed class CfNode
    {
        public CfNode(bool isLeaf) => IsLeaf = isLeaf;

        public bool IsLeaf { get; }

        public List<Subcluster> Subclusters { get; } = new List<Subcluster>();

        public CfNode? PreviousLeaf { get; set; }

        public CfNode? NextLeaf { get; set; }
    }
}
