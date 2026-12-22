namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Samples the neighbourhood of a batch of nodes, one hop per network layer, with at most a fixed number of neighbours
/// per node and hop (Hamilton et al. 2017, Algorithm 2). Neighbours are drawn without replacement and every node is
/// expanded once, as PyTorch Geometric's NeighborLoader does by default.
/// </summary>
internal sealed class GraphNeighborSampler<T>
{
    private readonly int[] _rowStarts;
    private readonly int[] _neighbors;
    private readonly T[] _weights;

    /// <summary>Reads the edges of an [nodes, nodes] adjacency: row i lists the nodes that node i aggregates.</summary>
    internal GraphNeighborSampler(Tensor<T> adjacency)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int nodes = adjacency.Shape[0];
        var values = adjacency.ToVector().ToArray();
        _rowStarts = new int[nodes + 1];
        var neighbors = new List<int>();
        var weights = new List<T>();
        for (int flat = 0; flat < values.Length; flat++)
        {
            if (!EqualityComparer<T>.Default.Equals(values[flat], numOps.Zero))
            {
                neighbors.Add(flat % nodes);
                weights.Add(values[flat]);
            }

            if ((flat + 1) % nodes == 0)
                _rowStarts[(flat + 1) / nodes] = neighbors.Count;
        }

        _neighbors = neighbors.ToArray();
        _weights = weights.ToArray();
    }

    /// <summary>
    /// Returns the sampled nodes, the batch's own nodes first and in the given order, and the adjacency of the sampled
    /// edges only. An edge between two sampled nodes that was not itself drawn is left out, so the limit holds.
    /// </summary>
    /// <summary>
    /// Turns sizes per graph layer, the layer next to the input first, into sizes per hop from the target nodes. The last
    /// size repeats and -1 stands for all neighbours.
    /// </summary>
    internal static int[] PerHop(int[] sizesPerLayer, int layers)
        => Enumerable.Range(0, layers)
            .Select(hop => sizesPerLayer[Math.Min(layers - 1 - hop, sizesPerLayer.Length - 1)])
            .Select(size => size == -1 ? int.MaxValue : size)
            .ToArray();

    internal (int[] Nodes, Tensor<T> Adjacency) Sample(int[] targets, IReadOnlyList<int> neighborsPerHop, Random random)
    {
        var nodes = new List<int>(targets);
        var rowOf = new Dictionary<int, int>();
        for (int i = 0; i < targets.Length; i++)
            rowOf.Add(targets[i], i);

        var edges = new List<(int Row, int Column, T Weight)>();
        int frontierStart = 0;
        foreach (int limit in neighborsPerHop)
        {
            int frontierEnd = nodes.Count;
            for (int row = frontierStart; row < frontierEnd; row++)
            {
                foreach (int edge in DrawEdges(nodes[row], limit, random))
                {
                    int neighbor = _neighbors[edge];
                    if (!rowOf.TryGetValue(neighbor, out int column))
                    {
                        column = nodes.Count;
                        rowOf.Add(neighbor, column);
                        nodes.Add(neighbor);
                    }

                    edges.Add((row, column, _weights[edge]));
                }
            }

            frontierStart = frontierEnd;
        }

        int count = nodes.Count;
        var adjacency = new T[checked(count * count)];
        for (int i = 0; i < adjacency.Length; i++) adjacency[i] = MathHelper.GetNumericOperations<T>().Zero;
        foreach (var (row, column, weight) in edges)
            adjacency[(row * count) + column] = weight;

        return (nodes.ToArray(), new Tensor<T>([count, count], new Vector<T>(adjacency)));
    }

    private int[] DrawEdges(int node, int limit, Random random)
    {
        int start = _rowStarts[node];
        int degree = _rowStarts[node + 1] - start;
        var edges = Enumerable.Range(start, degree).ToArray();
        if (degree <= limit) return edges;

        // Partial Fisher-Yates: the first `limit` entries are a uniform draw without replacement.
        for (int i = 0; i < limit; i++)
        {
            int swap = random.Next(i, degree);
            (edges[i], edges[swap]) = (edges[swap], edges[i]);
        }

        return edges.Take(limit).ToArray();
    }
}
