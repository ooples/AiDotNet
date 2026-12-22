using AiDotNet.Data.Structures;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The connections of an [nodes, nodes] graph, row by row: row i lists the nodes that node i collects from.
/// </summary>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphEdges<T>
{
    private readonly int[] _starts;

    internal GraphEdges(Tensor<T> graph)
    {
        NodeCount = graph.Shape[0];
        var values = ConversionsHelper.ToDoubles<T>(graph.ToVector().ToArray());
        _starts = new int[NodeCount + 1];
        var neighbors = new List<int>();
        var weights = new List<double>();
        for (int flat = 0; flat < values.Length; flat++)
        {
            if (values[flat] != 0.0)
            {
                neighbors.Add(flat % NodeCount);
                weights.Add(values[flat]);
            }

            if ((flat + 1) % NodeCount == 0) _starts[(flat + 1) / NodeCount] = neighbors.Count;
        }

        Neighbors = neighbors.ToArray();
        Weights = weights.ToArray();
    }

    internal int NodeCount { get; }

    /// <summary>The node at the other end of each edge.</summary>
    internal int[] Neighbors { get; }

    internal double[] Weights { get; }

    /// <summary>The number of the node's first edge.</summary>
    internal int Start(int node) => _starts[node];

    /// <summary>The number of nodes that a node collects from.</summary>
    internal int Degree(int node) => _starts[node + 1] - _starts[node];

    /// <summary>The size of each node's summed connection weights.</summary>
    internal double[] WeightSums()
        => Enumerable.Range(0, NodeCount)
            .Select(node => Enumerable.Range(Start(node), Degree(node)).Sum(edge => Weights[edge]))
            .ToArray();

    /// <summary>The collecting node of each edge.</summary>
    internal int[] Targets() => Enumerable.Range(0, NodeCount).SelectMany(node => Enumerable.Repeat(node, Degree(node))).ToArray();

    internal GraphTopology Topology() => new(NodeCount, Targets(), Neighbors);

    /// <summary>The weight with which <paramref name="target"/> collects from <paramref name="source"/>, or null if it does not.</summary>
    internal double? WeightOf(int target, int source)
    {
        // The nodes of a row are in order.
        int edge = target < 0 || target >= NodeCount ? -1 : Array.BinarySearch(Neighbors, Start(target), Degree(target), source);
        return edge < 0 ? null : Weights[edge];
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
    internal Tensor<T> Part(int[] nodes) => Matrix(nodes.Length, Between(nodes).Select(edge => (edge.Row, edge.Column, Weights[edge.Edge])));

    /// <summary>An [nodes, nodes] matrix; the weights of a repeated entry add up.</summary>
    internal static Tensor<T> Matrix(int nodes, IEnumerable<(int Row, int Column, double Weight)> entries)
    {
        var values = new double[checked(nodes * nodes)];
        foreach (var (row, column, weight) in entries) values[(row * nodes) + column] += weight;
        return new Tensor<T>([nodes, nodes], new Vector<T>(ConversionsHelper.FromDoubles<T>(values)));
    }
}
