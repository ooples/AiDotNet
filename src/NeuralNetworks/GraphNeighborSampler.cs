namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Samples the neighbourhood of a batch of nodes, one hop per network layer, with at most a fixed number of neighbours
/// per node and hop (Hamilton et al. 2017, Algorithm 2).
/// </summary>
internal sealed class GraphNeighborSampler<T>(GraphEdges<T> edges)
{
    // For sampling with repeats: every node's edges, cut or filled up to one length.
    private int[][]? _keptEdges;

    internal GraphNeighborSampler(Tensor<T> adjacency) : this(new GraphEdges<T>(adjacency)) { }

    /// <summary>
    /// Turns sizes per graph layer, the layer next to the input first, into sizes per hop from the target nodes. The last
    /// size repeats and -1 stands for all neighbours.
    /// </summary>
    internal static int[] PerHop(int[] sizesPerLayer, int layers)
        => Enumerable.Range(0, layers)
            .Select(hop => sizesPerLayer[Math.Min(layers - 1 - hop, sizesPerLayer.Length - 1)])
            .Select(size => size == -1 ? int.MaxValue : size)
            .ToArray();

    /// <summary>
    /// Returns the sampled nodes, the batch's own nodes first and in the given order, and the adjacency of the sampled
    /// edges only. An edge between two sampled nodes that was not itself drawn is left out, so the limit holds. Neighbours are
    /// drawn without replacement and every node is expanded once, as PyTorch Geometric's NeighborLoader does by default.
    /// </summary>
    internal (int[] Nodes, Tensor<T> Adjacency) Sample(int[] targets, IReadOnlyList<int> neighborsPerHop, Random random)
    {
        var nodes = new List<int>(targets);
        var rowOf = new Dictionary<int, int>();
        for (int i = 0; i < targets.Length; i++)
            rowOf.Add(targets[i], i);

        var drawn = new List<(int Row, int Column, double Weight)>();
        int frontierStart = 0;
        foreach (int limit in neighborsPerHop)
        {
            int frontierEnd = nodes.Count;
            for (int row = frontierStart; row < frontierEnd; row++)
            {
                foreach (int edge in DrawEdges(nodes[row], limit, random))
                {
                    int neighbor = edges.Neighbors[edge];
                    if (!rowOf.TryGetValue(neighbor, out int column))
                    {
                        column = nodes.Count;
                        rowOf.Add(neighbor, column);
                        nodes.Add(neighbor);
                    }

                    drawn.Add((row, column, edges.Weights[edge]));
                }
            }

            frontierStart = frontierEnd;
        }

        return (nodes.ToArray(), GraphEdges<T>.Matrix(nodes.Count, drawn));
    }

    /// <summary>
    /// Cuts every node's list of neighbours to <paramref name="length"/>, or fills it up by drawing with repeats, once for
    /// all batches (construct_adj in the GraphSAGE authors' minibatch.py).
    /// </summary>
    internal void KeepNeighbors(int length, Random random)
        => KeepNeighbors(Enumerable.Range(0, edges.NodeCount).Select(node =>
        {
            int degree = edges.Degree(node);
            if (degree == 0) return [];
            return degree >= length
                ? DrawEdges(node, length, random)
                : Enumerable.Range(0, length).Select(_ => edges.Start(node) + random.Next(degree)).ToArray();
        }).ToArray());

    /// <summary>Uses the given edges for each node; a node without neighbours has none.</summary>
    internal void KeepNeighbors(int[][] keptEdges) => _keptEdges = keptEdges;

    /// <summary>
    /// Samples as the GraphSAGE authors' UniformNeighborSampler: each hop shuffles the positions of the kept lists once for
    /// all nodes and takes the first ones, so a node can appear more than once and then counts more than once.
    /// </summary>
    /// <remarks>
    /// The authors compute a node that is reached at two hops twice, each time from the neighbours drawn at that hop. Here it
    /// has one row for each hop, which gives the same values.
    /// </remarks>
    /// <param name="targets">The batch's own nodes.</param>
    /// <param name="neighborsPerHop">The neighbours per hop, the hop next to the batch's nodes first.</param>
    /// <param name="random">The random numbers.</param>
    /// <param name="joinRepeats">
    /// Whether a node drawn several times in a hop gets one row, reached by the summed weights. That is smaller, but wrong
    /// for a layer that reads only whether a connection exists.
    /// </param>
    /// <returns>The node of each row, the batch's own nodes first, and the adjacency between the rows.</returns>
    internal (int[] Nodes, Tensor<T> Adjacency) SampleWithRepeats(
        int[] targets, IReadOnlyList<int> neighborsPerHop, Random random, bool joinRepeats)
    {
        int length = _keptEdges?.Max(kept => kept.Length) ?? 0;
        return SampleWithRepeats(targets, neighborsPerHop.Select(size =>
        {
            var positions = Enumerable.Range(0, length).ToArray();
            GraphSampling.Shuffle(positions, random);
            return positions.Take(size).ToArray();
        }).ToArray(), joinRepeats);
    }

    /// <summary>The same with the positions that each hop takes from the kept lists.</summary>
    internal (int[] Nodes, Tensor<T> Adjacency) SampleWithRepeats(
        int[] targets, IReadOnlyList<int[]> positionsPerHop, bool joinRepeats)
    {
        var kept = _keptEdges ?? throw new InvalidOperationException("KeepNeighbors has to run first.");
        var nodes = new List<int>(targets);
        var drawn = new List<(int Row, int Column, double Weight)>();
        int hopStart = 0;
        foreach (var positions in positionsPerHop)
        {
            int hopEnd = nodes.Count;
            var rowOf = new Dictionary<int, int>();
            for (int row = hopStart; row < hopEnd; row++)
            {
                if (kept[nodes[row]].Length == 0) continue;
                foreach (int position in positions)
                {
                    int edge = kept[nodes[row]][position];
                    int neighbor = edges.Neighbors[edge];
                    if (!joinRepeats || !rowOf.TryGetValue(neighbor, out int column))
                    {
                        column = nodes.Count;
                        rowOf[neighbor] = column;
                        nodes.Add(neighbor);
                    }

                    drawn.Add((row, column, edges.Weights[edge]));
                }
            }

            hopStart = hopEnd;
        }

        return (nodes.ToArray(), GraphEdges<T>.Matrix(nodes.Count, drawn));
    }

    private int[] DrawEdges(int node, int limit, Random random)
    {
        int degree = edges.Degree(node);
        var all = Enumerable.Range(edges.Start(node), degree).ToArray();
        if (degree <= limit) return all;

        // Partial Fisher-Yates: the first `limit` entries are a uniform draw without replacement.
        for (int i = 0; i < limit; i++)
        {
            int swap = random.Next(i, degree);
            (all[i], all[swap]) = (all[swap], all[i]);
        }

        return all.Take(limit).ToArray();
    }
}
