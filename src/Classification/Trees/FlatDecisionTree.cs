namespace AiDotNet.Classification.Trees;

/// <summary>
/// A trained decision tree as flat arrays, for evaluating many rows: no recursion, no per-row allocation, and the
/// thresholds as doubles compared against a row already converted to doubles.
/// </summary>
/// <remarks>
/// <para>
/// Nodes are laid out in preorder, so a node's left child is the next node, and each node is one small struct: a step
/// down the tree reads one cache line.
/// </para>
/// <para>
/// A row goes left when its value is not above the threshold, as the tree's own traversal does
/// (<c>Compare(value, threshold) &lt;= 0</c>); a NaN value goes left in both. Converting to double keeps every
/// comparison only for <c>double</c> and <c>float</c> features, so callers use this for those types alone.
/// </para>
/// </remarks>
internal sealed class FlatDecisionTree<T>
{
    /// <summary>A split (<see cref="Feature"/> &gt;= 0) or a leaf (<see cref="Feature"/> = -1).</summary>
    private struct Node
    {
        public double Threshold;
        public int Feature;

        /// <summary>A split's right child; a leaf's index into the leaf probabilities.</summary>
        public int Next;
    }

    private readonly Node[] _nodes;
    private readonly List<Vector<T>> _leaves = new();
    private int _laid;

    private FlatDecisionTree(int nodes)
    {
        _nodes = new Node[nodes];
    }

    /// <summary>Flattens the tree under <paramref name="root"/>.</summary>
    internal static FlatDecisionTree<T> From(DecisionNode<T> root)
    {
        int count = 0;
        var walk = new Stack<DecisionNode<T>>();
        walk.Push(root);
        while (walk.Count > 0)
        {
            var node = walk.Pop();
            count++;
            if (!node.IsLeaf)
            {
                walk.Push(LeftOf(node));
                walk.Push(RightOf(node));
            }
        }

        var tree = new FlatDecisionTree<T>(count);
        tree.Lay(root, MathHelper.GetNumericOperations<T>());
        int? width = tree._leaves.Count == 0 ? (int?)null : tree._leaves[0].Length;
        foreach (var leaf in tree._leaves)
        {
            if (leaf.Length != width)
            {
                width = null;
                break;
            }
        }

        tree.LeafWidth = width;
        return tree;
    }

    /// <summary>Lays out <paramref name="node"/> and its subtree in preorder; returns the node's index.</summary>
    private int Lay(DecisionNode<T> node, INumericOperations<T> numOps)
    {
        if (!DeepRecursion.HasRoom()) return DeepRecursion.OnNewStack(() => Lay(node, numOps));

        int index = _laid++;
        if (node.IsLeaf)
        {
            _nodes[index].Feature = -1;
            _nodes[index].Next = _leaves.Count;
            _leaves.Add(node.ClassProbabilities
                ?? throw new InvalidOperationException("ClassProbabilities has not been initialized."));
            return index;
        }

        _nodes[index].Feature = node.FeatureIndex;
        _nodes[index].Threshold = numOps.ToDouble(node.Threshold);
        Lay(LeftOf(node), numOps);
        _nodes[index].Next = Lay(RightOf(node), numOps);
        return index;
    }

    private static DecisionNode<T> LeftOf(DecisionNode<T> node) =>
        node.Left ?? throw new InvalidOperationException("node.Left is null where it is required.");

    private static DecisionNode<T> RightOf(DecisionNode<T> node) =>
        node.Right ?? throw new InvalidOperationException("node.Right is null where it is required.");

    /// <summary>The length every leaf's probabilities share, or null when the leaves differ (fixed at flattening).</summary>
    public int? LeafWidth { get; private set; }

    /// <summary>
    /// The class probabilities of every row of <paramref name="input"/>: each row walks the flat tree and copies its
    /// leaf's probabilities, the same leaf (and so the same values) the recursive traversal reaches. Only exact for
    /// <c>double</c> and <c>float</c> features (see the remarks on the type).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Each row walks the flat tree; double uses zero-copy span, other T converts one row at a time.")]
    public Matrix<T> PredictLeaves(Matrix<T> input, int width)
    {
        int rows = input.Rows;
        int columns = input.Columns;
        var result = new Matrix<T>(rows, width);
        var target = result.AsWritableSpan();
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            for (int r = 0; r < rows; r++)
            {
                var src = input.GetRowReadOnlySpan(r);
                var rowSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src)),
                    columns);
                Leaf(rowSpan).AsSpan().Slice(0, width).CopyTo(target.Slice(r * width, width));
            }

            return result;
        }
#endif
        var numOps = MathHelper.GetNumericOperations<T>();
        var rowBuffer = new double[columns];
        for (int r = 0; r < rows; r++)
        {
            var src = input.GetRowReadOnlySpan(r);
            for (int c = 0; c < columns; c++) rowBuffer[c] = numOps.ToDouble(src[c]);
            Leaf(rowBuffer, 0).AsSpan().Slice(0, width).CopyTo(target.Slice(r * width, width));
        }

        return result;
    }

    /// <summary>The class probabilities of the leaf reached by <paramref name="row"/>.</summary>
    public Vector<T> Leaf(ReadOnlySpan<double> row)
    {
        int index = 0;
        while (true)
        {
            ref Node node = ref _nodes[index];
            if (node.Feature < 0)
                return _leaves[node.Next];
            index = row[node.Feature] > node.Threshold ? node.Next : index + 1;
        }
    }

    /// <summary>The class probabilities of the leaf reached by the row starting at <paramref name="offset"/>.</summary>
    public Vector<T> Leaf(double[] rows, int offset)
    {
        int index = 0;
        while (true)
        {
            ref Node node = ref _nodes[index];
            if (node.Feature < 0)
                return _leaves[node.Next];
            index = rows[offset + node.Feature] > node.Threshold ? node.Next : index + 1;
        }
    }
}
