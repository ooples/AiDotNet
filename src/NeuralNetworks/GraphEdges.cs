using System.Runtime.CompilerServices;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The connections of an [nodes, nodes] graph, row by row: row i lists the nodes that node i collects from.
/// </summary>
/// <remarks>
/// Each connection appears once, in the order of its row and column; repeated entries of a sparse tensor have been added
/// up and entries of 0 left out. The object never changes, so what is computed from it is kept.
/// </remarks>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphEdges<T>
{
    /// <summary>A graph is kept as edges when at most one in this many entries is a connection.</summary>
    private const int EntriesPerEdge = 8;

    private static readonly ConditionalWeakTable<Tensor<T>, Known> Graphs = new();

    private static readonly ConditionalWeakTable<Tensor<T>, Tensor<T>> StoredGraphs = new();

    private readonly int[] _starts;
    private Tensor<T>? _tensor;
    private Tensor<int>? _sources;
    private Tensor<int>? _targets;
    private Tensor<T>? _weightRow;
    private Tensor<T>? _degreeColumn;
    private bool? _hasOnlyOnes;
    private (CsrGraph Pattern, Tensor<T>? Gate)? _attention;
    private (int[] Rows, Tensor<int> Indices)? _selectedRows;

    private GraphEdges(int[] starts, int[] neighbors, double[] weights)
    {
        NodeCount = starts.Length - 1;
        _starts = starts;
        Neighbors = neighbors;
        Weights = weights;
    }

    /// <summary>The edges of a [nodes, nodes] graph, dense or sparse; read again only after the tensor was changed.</summary>
    internal static GraphEdges<T> Of(Tensor<T> graph)
    {
        if (Graphs.TryGetValue(graph, out var known) && known.IsCurrent(graph)) return known.Edges;
        var sparse = graph as SparseTensor<T> ?? SparseTensor<T>.FromDense(graph);
        var entries = sparse.ToCoo();
        var weights = ConversionsHelper.ToDoubles<T>(entries.Values);
        return Remember(graph, FromEntries(sparse.Rows, entries.RowIndices, entries.ColumnIndices, weights));
    }

    /// <summary>The edges of a list of entries; the weights of a repeated entry add up.</summary>
    internal static GraphEdges<T> FromEntries(int nodes, IReadOnlyCollection<(int Row, int Column, double Weight)> entries)
        => FromEntries(
            nodes, entries.Select(entry => entry.Row).ToArray(), entries.Select(entry => entry.Column).ToArray(),
            entries.Select(entry => entry.Weight).ToArray());

    /// <summary>
    /// The graph in the form the layers aggregate over: a sparse tensor when it has few connections, else the dense matrix.
    /// </summary>
    /// <param name="graph">[nodes, nodes], or [batch, nodes, nodes], which stays as it is.</param>
    internal static Tensor<T> Compact(Tensor<T> graph)
        => graph.Rank == 2 && graph.Shape[0] == graph.Shape[1] ? Of(graph).ToTensor(graph) : graph;

    /// <summary>The graph as a dense matrix.</summary>
    internal static Tensor<T> Dense(Tensor<T> graph) => graph is SparseTensor<T> sparse ? sparse.ToDense() : graph;

    /// <summary>A graph given as entries, in the form of <see cref="Compact"/>; the weights of a repeated entry add up.</summary>
    internal static Tensor<T> Matrix(int nodes, IReadOnlyCollection<(int Row, int Column, double Weight)> entries)
        => FromEntries(nodes, entries).ToTensor();

    /// <summary>
    /// The form in which a layer keeps its graph, so that it is saved, loaded and cloned like every other tensor: a dense
    /// graph is kept as it is, and a sparse one as a dense [1, 1, 1 + edges, 3] table of its size and its connections.
    /// </summary>
    internal static Tensor<T>? Stored(Tensor<T>? graph)
    {
        if (graph is not SparseTensor<T>) return graph;
        var edges = Of(graph);
        if (Graphs.TryGetValue(graph, out var known) && known.Table is { } table) return table;
        var targets = edges.Targets();
        var values = new double[3 * (targets.Length + 1)];
        values[0] = edges.NodeCount;
        for (int edge = 0; edge < targets.Length; edge++)
        {
            values[(3 * edge) + 3] = targets[edge];
            values[(3 * edge) + 4] = edges.Neighbors[edge];
            values[(3 * edge) + 5] = edges.Weights[edge];
        }

        var stored = ConversionsHelper.FromDoubles<T>(values);
        var kept = ConversionsHelper.ToDoubles<T>(stored);
        for (int i = 0; i < values.Length; i++)
        {
            // Every third value from the sixth on is a weight, the others are node numbers.
            if ((i < 3 || i % 3 != 2) && kept[i] != values[i])
                throw new ArgumentException($"{typeof(T).Name} cannot hold the node number {values[i]} exactly, so it cannot hold this graph.", nameof(graph));
        }

        table = new Tensor<T>([1, 1, targets.Length + 1, 3], new Vector<T>(stored));
        if (known is not null) known.Table = table;
        StoredGraphs.Add(table, graph);
        return table;
    }

    /// <summary>Whether the graph of a layer is a sparse one in the form of <see cref="Stored"/>. A dense graph has 2 or 3 axes.</summary>
    internal static bool IsStoredTable(Tensor<T> graph) => graph.Rank == 4 && graph.Shape[0] == 1 && graph.Shape[1] == 1 && graph.Shape[3] == 3;

    /// <summary>The graph that a layer keeps in the form of <see cref="Stored"/>.</summary>
    internal static Tensor<T>? Restored(Tensor<T>? stored)
    {
        if (stored is null || !IsStoredTable(stored)) return stored;
        return StoredGraphs.GetValue(stored, table =>
        {
            var values = ConversionsHelper.ToDoubles<T>(table.ToVector().ToArray());
            int count = (values.Length / 3) - 1, nodes = (int)values[0];
            var rows = new int[count];
            var columns = new int[count];
            var weights = new double[count];
            for (int edge = 0; edge < count; edge++)
            {
                rows[edge] = (int)values[(3 * edge) + 3];
                columns[edge] = (int)values[(3 * edge) + 4];
                weights[edge] = values[(3 * edge) + 5];
            }

            return FromEntries(nodes, rows, columns, weights).ToSparse();
        });
    }

    internal int NodeCount { get; }

    /// <summary>The node at the other end of each edge.</summary>
    internal int[] Neighbors { get; }

    internal double[] Weights { get; }

    /// <summary>[edges]: the node each edge brings features from.</summary>
    internal Tensor<int> SourceIndices => _sources ??= new Tensor<int>(Neighbors, [Neighbors.Length]);

    /// <summary>[edges]: the node that collects over each edge.</summary>
    internal Tensor<int> TargetIndices => _targets ??= new Tensor<int>(Targets(), [Neighbors.Length]);

    /// <summary>[1, edges, 1]: the weights.</summary>
    internal Tensor<T> WeightRow
        => _weightRow ??= new Tensor<T>([1, Weights.Length, 1], new Vector<T>(ConversionsHelper.FromDoubles<T>(Weights)));

    /// <summary>[1, nodes, 1]: the summed connection weights.</summary>
    internal Tensor<T> DegreeColumn
        => _degreeColumn ??= new Tensor<T>([1, NodeCount, 1], new Vector<T>(ConversionsHelper.FromDoubles<T>(WeightSums())));

    /// <summary>The indices of some rows; equal rows after each other give the same tensor.</summary>
    internal Tensor<int> RowIndices(int[] rows)
    {
        if (_selectedRows is { } selected && selected.Rows.SequenceEqual(rows)) return selected.Indices;
        var copy = (int[])rows.Clone();
        var indices = new Tensor<int>(copy, [copy.Length]);
        _selectedRows = (copy, indices);
        return indices;
    }

    /// <summary>Whether every connection has weight 1.</summary>
    internal bool HasOnlyOnes => _hasOnlyOnes ??= Array.TrueForAll(Weights, weight => weight == 1.0);

    /// <summary>
    /// The pattern the attention operation reads. It needs a neighbour in every row, so a node without one gets itself, and
    /// the gate, [nodes, 1], is 0 for such a node and 1 for the others; it is null when every node has a neighbour.
    /// </summary>
    internal (CsrGraph Pattern, Tensor<T>? Gate) Attention => _attention ??= CreateAttention();

    /// <summary>The number of the node's first edge.</summary>
    internal int Start(int node) => _starts[node];

    /// <summary>The number of nodes that a node collects from.</summary>
    internal int Degree(int node) => _starts[node + 1] - _starts[node];

    /// <summary>The size of each node's summed connection weights.</summary>
    internal double[] WeightSums()
    {
        var sums = new double[NodeCount];
        for (int node = 0; node < NodeCount; node++)
        {
            for (int edge = _starts[node]; edge < _starts[node + 1]; edge++) sums[node] += Weights[edge];
        }

        return sums;
    }

    /// <summary>The collecting node of each edge.</summary>
    internal int[] Targets()
    {
        var targets = new int[Neighbors.Length];
        for (int node = 0; node < NodeCount; node++)
        {
            for (int edge = _starts[node]; edge < _starts[node + 1]; edge++) targets[edge] = node;
        }

        return targets;
    }

    internal GraphTopology Topology() => new(NodeCount, Targets(), Neighbors);

    /// <summary>The weight with which <paramref name="target"/> collects from <paramref name="source"/>, or null if it does not.</summary>
    internal double? WeightOf(int target, int source) => EdgeOf(target, source) is { } edge ? Weights[edge] : null;

    /// <summary>The number of the edge over which <paramref name="target"/> collects from <paramref name="source"/>, or null.</summary>
    internal int? EdgeOf(int target, int source)
    {
        // The nodes of a row are in order.
        int edge = target < 0 || target >= NodeCount ? -1 : Array.BinarySearch(Neighbors, Start(target), Degree(target), source);
        return edge < 0 ? null : edge;
    }

    /// <summary>The edges between the given nodes, with their rows and columns in the part.</summary>
    internal List<(int Row, int Column, int Edge)> Between(int[] nodes)
    {
        var positions = new Dictionary<int, int>();
        for (int i = 0; i < nodes.Length; i++) positions.Add(nodes[i], i);
        var edges = new List<(int, int, int)>();
        for (int row = 0; row < nodes.Length; row++)
        {
            for (int edge = Start(nodes[row]); edge < Start(nodes[row]) + Degree(nodes[row]); edge++)
            {
                if (positions.TryGetValue(Neighbors[edge], out int column)) edges.Add((row, column, edge));
            }
        }

        return edges;
    }

    /// <summary>The graph of the given nodes with every connection between them.</summary>
    internal Tensor<T> Part(int[] nodes)
        => Matrix(nodes.Length, Between(nodes).Select(edge => (edge.Row, edge.Column, Weights[edge.Edge])).ToList());

    /// <summary>The same connections with other weights; a connection of weight 0 is left out.</summary>
    /// <param name="weight">The new weight for a row, a column and the present weight.</param>
    internal GraphEdges<T> Reweighted(Func<int, int, double, double> weight)
    {
        var targets = Targets();
        var weights = new double[Weights.Length];
        for (int edge = 0; edge < weights.Length; edge++) weights[edge] = weight(targets[edge], Neighbors[edge], Weights[edge]);
        return FromEntries(NodeCount, targets, Neighbors, weights);
    }

    /// <summary>Adds <paramref name="weight"/> to each node's connection with itself.</summary>
    internal GraphEdges<T> WithSelfLoops(double weight)
    {
        var nodes = Enumerable.Range(0, NodeCount).ToArray();
        return FromEntries(
            NodeCount, Targets().Concat(nodes).ToArray(), Neighbors.Concat(nodes).ToArray(),
            Weights.Concat(Enumerable.Repeat(weight, NodeCount)).ToArray());
    }

    /// <summary>The graph whose row i lists the nodes that node i collects from.</summary>
    /// <param name="direction">Which end of an edge collects, when row i of this graph lists the edges that start in i.</param>
    internal GraphEdges<T> Directed(GraphAggregationDirection direction)
    {
        if (direction == GraphAggregationDirection.EdgeTargets) return this;
        var reversed = FromEntries(NodeCount, Neighbors, Targets(), Weights);
        if (direction == GraphAggregationDirection.EdgeSources) return reversed;

        // The larger weight where both directions exist.
        var entries = new List<(int, int, double)>();
        foreach (var (edges, other) in new[] { (this, reversed), (reversed, this) })
        {
            var targets = edges.Targets();
            for (int edge = 0; edge < targets.Length; edge++)
            {
                double? opposite = other.WeightOf(targets[edge], edges.Neighbors[edge]);
                if (opposite is null) entries.Add((targets[edge], edges.Neighbors[edge], edges.Weights[edge]));
                else if (ReferenceEquals(edges, this))
                    entries.Add((targets[edge], edges.Neighbors[edge], Math.Max(edges.Weights[edge], opposite.Value)));
            }
        }

        return FromEntries(NodeCount, entries);
    }

    /// <summary>One graph whose blocks are the given graphs, with no connection between them.</summary>
    internal static GraphEdges<T> Join(IReadOnlyList<GraphEdges<T>> graphs)
    {
        int nodes = graphs.Sum(graph => graph.NodeCount), edges = graphs.Sum(graph => graph.Neighbors.Length);
        var starts = new int[nodes + 1];
        var neighbors = new int[edges];
        var weights = new double[edges];
        int firstNode = 0, firstEdge = 0;
        foreach (var graph in graphs)
        {
            for (int node = 0; node < graph.NodeCount; node++) starts[firstNode + node + 1] = firstEdge + graph._starts[node + 1];
            for (int edge = 0; edge < graph.Neighbors.Length; edge++) neighbors[firstEdge + edge] = firstNode + graph.Neighbors[edge];
            graph.Weights.CopyTo(weights, firstEdge);
            firstNode += graph.NodeCount;
            firstEdge += graph.Neighbors.Length;
        }

        return new GraphEdges<T>(starts, neighbors, weights);
    }

    /// <summary>The graph in the form of <see cref="Compact"/>.</summary>
    /// <param name="dense">The dense matrix, if there is one already.</param>
    internal Tensor<T> ToTensor(Tensor<T>? dense = null)
    {
        if (_tensor is not null) return _tensor;
        bool isSparse = (long)Neighbors.Length * EntriesPerEdge <= (long)NodeCount * NodeCount;
        // A caller's matrix is not kept: it may change, and these edges may not.
        if (!isSparse && dense is not null and not SparseTensor<T>) return dense;
        if (isSparse) return ToSparse();
        _tensor = CreateSparse().ToDense();
        Remember(_tensor, this);
        return _tensor;
    }

    private Tensor<T> ToSparse()
    {
        _tensor = CreateSparse();
        Remember(_tensor, this);
        return _tensor;
    }

    private SparseTensor<T> CreateSparse()
        => SparseTensor<T>.FromCsr(NodeCount, NodeCount, _starts, Neighbors, ConversionsHelper.FromDoubles<T>(Weights));

    private static GraphEdges<T> Remember(Tensor<T> graph, GraphEdges<T> edges)
    {
        Graphs.Remove(graph);
        Graphs.Add(graph, new Known(graph, edges));
        return edges;
    }

    private static GraphEdges<T> FromEntries(int nodes, int[] rows, int[] columns, double[] weights)
    {
        // Two stable counting sorts: by column, then by row.
        var order = Sorted(Sorted(Enumerable.Range(0, rows.Length).ToArray(), columns, nodes), rows, nodes);
        var starts = new int[nodes + 1];
        var neighbors = new int[order.Length];
        var kept = new double[order.Length];
        int count = 0;
        for (int i = 0; i < order.Length;)
        {
            int row = rows[order[i]], column = columns[order[i]];
            double weight = 0.0;
            for (; i < order.Length && rows[order[i]] == row && columns[order[i]] == column; i++) weight += weights[order[i]];
            if (weight == 0.0) continue;
            neighbors[count] = column;
            kept[count++] = weight;
            starts[row + 1]++;
        }

        for (int node = 0; node < nodes; node++) starts[node + 1] += starts[node];
        Array.Resize(ref neighbors, count);
        Array.Resize(ref kept, count);
        return new GraphEdges<T>(starts, neighbors, kept);
    }

    private static int[] Sorted(int[] order, int[] keys, int nodes)
    {
        var next = new int[nodes + 1];
        foreach (int key in keys)
        {
            if (key < 0 || key >= nodes)
                throw new ArgumentException($"The graph has {nodes} nodes, but one of its connections names node {key}.");
            next[key + 1]++;
        }

        for (int node = 0; node < nodes; node++) next[node + 1] += next[node];
        var sorted = new int[order.Length];
        foreach (int entry in order) sorted[next[keys[entry]]++] = entry;
        return sorted;
    }

    private (CsrGraph Pattern, Tensor<T>? Gate) CreateAttention()
    {
        var alone = Enumerable.Range(0, NodeCount).Where(node => Degree(node) == 0).ToArray();
        if (alone.Length == 0) return (new CsrGraph(NodeCount, _starts, Neighbors), null);
        var completed = FromEntries(
            NodeCount, Targets().Concat(alone).ToArray(), Neighbors.Concat(alone).ToArray(),
            Enumerable.Repeat(1.0, Neighbors.Length + alone.Length).ToArray());
        var gate = Enumerable.Range(0, NodeCount).Select(node => Degree(node) == 0 ? 0.0 : 1.0).ToArray();
        return (
            new CsrGraph(NodeCount, completed._starts, completed.Neighbors),
            new Tensor<T>([NodeCount, 1], new Vector<T>(ConversionsHelper.FromDoubles<T>(gate))));
    }

    private sealed class Known(Tensor<T> graph, GraphEdges<T> edges)
    {
        private readonly WeakReference<object> _storage = new(graph.StorageIdentity);
        private readonly int _version = graph.StorageMutationVersion;

        internal GraphEdges<T> Edges { get; } = edges;

        /// <summary>The graph in the form of <see cref="Stored"/>, once asked for.</summary>
        internal Tensor<T>? Table { get; set; }

        internal bool IsCurrent(Tensor<T> tensor)
            => tensor.StorageMutationVersion == _version && _storage.TryGetTarget(out var storage)
                && ReferenceEquals(storage, tensor.StorageIdentity);
    }
}
