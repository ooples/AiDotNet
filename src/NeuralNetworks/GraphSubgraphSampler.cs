using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Draws random parts of a graph and measures how often nodes and connections occur in them (GraphSAINT, Zeng et al. 2020,
/// github.com/GraphSAINT/GraphSAINT).
/// </summary>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphSubgraphSampler<T>
{
    private const int DefaultCoverage = 50;
    private const int DefaultWalkLength = 2;
    private const int DefaultMaxFrontierDegree = 100000;

    // The authors' weight for what was never drawn, and their upper limit for a connection's weight.
    private const double NeverDrawn = 0.1;
    private const double LargestCorrection = 1e4;

    private readonly GraphEdges<T> _edges;
    private readonly int[] _trainingNodes;
    private readonly GraphTrainingOptions _options;
    private readonly int _size;
    private readonly double[] _cumulated = [];
    private readonly (int First, int Second)[] _pairs = [];
    private readonly int[] _frontierWeights = [];
    private readonly List<int[]> _drawnBefore = [];

    internal GraphSubgraphSampler(GraphEdges<T> edges, int[] trainingNodes, GraphTrainingOptions options, Random random)
    {
        _edges = edges;
        _trainingNodes = trainingNodes;
        _options = options;
        _size = options.SubgraphSize ?? throw new ArgumentException($"{nameof(options.SubgraphSize)} is not set.", nameof(options));

        var degrees = edges.WeightSums().Select(Math.Abs).ToArray();
        switch (Method)
        {
            case GraphSubgraphMethod.Nodes:
                _cumulated = Cumulated(trainingNodes.Select(node => degrees[node]));
                RequireConnections(_cumulated);
                break;
            case GraphSubgraphMethod.Edges:
                var chances = new SortedDictionary<(int, int), double>();
                for (int node = 0; node < edges.NodeCount; node++)
                {
                    for (int edge = edges.Start(node); edge < edges.Start(node) + edges.Degree(node); edge++)
                    {
                        int other = edges.Neighbors[edge];
                        var pair = (Math.Min(node, other), Math.Max(node, other));
                        chances.TryGetValue(pair, out double chance);
                        chances[pair] = chance + (degrees[node] == 0.0 ? 0.0 : Math.Abs(edges.Weights[edge]) / degrees[node]);
                    }
                }

                _pairs = chances.Keys.ToArray();
                _cumulated = Cumulated(chances.Values);
                RequireConnections(_cumulated);
                break;
            case GraphSubgraphMethod.Frontier:
                int most = options.MaxFrontierDegree ?? DefaultMaxFrontierDegree;
                _frontierWeights = Enumerable.Range(0, edges.NodeCount).Select(node => Math.Min(edges.Degree(node), most)).ToArray();
                break;
        }

        int coverage = options.SampleCoverage ?? DefaultCoverage;
        if (coverage == 0) return;
        long nodesDrawn = 0;
        while (nodesDrawn <= (long)coverage * trainingNodes.Length)
        {
            _drawnBefore.Add(Draw(random));
            nodesDrawn += _drawnBefore[_drawnBefore.Count - 1].Length;
        }

        (NodeWeights, EdgeCorrections) = Corrections(edges, _drawnBefore, trainingNodes.Length);
    }

    private GraphSubgraphMethod Method => _options.SubgraphMethod ?? GraphSubgraphMethod.RandomWalks;

    private int WalkLength => _options.WalkLength ?? DefaultWalkLength;

    /// <summary>The weight of each training node's loss, or null without correction.</summary>
    internal double[]? NodeWeights { get; }

    /// <summary>What each edge's scaled weight is multiplied by, or null without correction.</summary>
    internal double[]? EdgeCorrections { get; }

    /// <summary>The steps of an epoch: as many as it takes to draw as many nodes as there are to learn from.</summary>
    internal static int StepsPerEpoch(GraphTrainingOptions options, long trainingNodes)
    {
        if (options.StepsPerEpoch is int steps) return steps;
        long size = options.SubgraphSize ?? 1;
        long drawn = (options.SubgraphMethod ?? GraphSubgraphMethod.RandomWalks) switch
        {
            GraphSubgraphMethod.Edges => 2 * size,
            GraphSubgraphMethod.RandomWalks => size * Math.Max(1, options.WalkLength ?? DefaultWalkLength),
            _ => size,
        };
        return (int)((trainingNodes + drawn - 1) / drawn);
    }

    /// <summary>The subgraph of a step. The ones drawn to measure the weights are used first, the last one first.</summary>
    /// <param name="step">The step, counted from 0 over all epochs.</param>
    /// <param name="random">Random numbers for a step after those.</param>
    internal int[] ForStep(long step, Random random)
        => step < _drawnBefore.Count ? _drawnBefore[_drawnBefore.Count - 1 - (int)step] : Draw(random);

    /// <summary>The authors' weights from how often each node and edge was drawn (Minibatch.set_sampler).</summary>
    internal static (double[] NodeWeights, double[] EdgeCorrections) Corrections(
        GraphEdges<T> edges, IReadOnlyList<int[]> subgraphs, int trainingNodes)
    {
        var nodeCounts = new int[edges.NodeCount];
        var edgeCounts = new int[edges.Neighbors.Length];
        foreach (var subgraph in subgraphs)
        {
            foreach (int node in subgraph) nodeCounts[node]++;
            foreach (var (_, _, edge) in edges.Between(subgraph)) edgeCounts[edge]++;
        }

        var corrections = new double[edgeCounts.Length];
        for (int node = 0; node < edges.NodeCount; node++)
        {
            for (int edge = edges.Start(node); edge < edges.Start(node) + edges.Degree(node); edge++)
            {
                corrections[edge] = nodeCounts[node] == 0 ? NeverDrawn
                    : edgeCounts[edge] == 0 ? LargestCorrection
                    : Math.Min(LargestCorrection, (double)nodeCounts[node] / edgeCounts[edge]);
            }
        }

        var nodeWeights = nodeCounts
            .Select(count => subgraphs.Count / (count == 0 ? NeverDrawn : count) / trainingNodes)
            .ToArray();
        return (nodeWeights, corrections);
    }

    private int[] Draw(Random random)
    {
        var nodes = new SortedSet<int>();
        switch (Method)
        {
            case GraphSubgraphMethod.Nodes:
                for (int i = 0; i < _size; i++) nodes.Add(_trainingNodes[Pick(random)]);
                break;
            case GraphSubgraphMethod.Edges:
                for (int i = 0; i < _size; i++)
                {
                    var (first, second) = _pairs[Pick(random)];
                    nodes.Add(first);
                    nodes.Add(second);
                }

                break;
            case GraphSubgraphMethod.RandomWalks:
                for (int i = 0; i < _size; i++)
                {
                    int node = _trainingNodes[random.Next(_trainingNodes.Length)];
                    nodes.Add(node);
                    for (int step = 0; step < WalkLength && _edges.Degree(node) > 0; step++)
                    {
                        node = RandomNeighbor(node, random);
                        nodes.Add(node);
                    }
                }

                break;
            default:
                MoveFrontier(nodes, random);
                break;
        }

        return nodes.ToArray();
    }

    private int RandomNeighbor(int node, Random random)
        => _edges.Neighbors[_edges.Start(node) + random.Next(_edges.Degree(node))];

    private void MoveFrontier(SortedSet<int> nodes, Random random)
    {
        int length = _options.FrontierSize ?? throw new InvalidOperationException($"{nameof(_options.FrontierSize)} is not set.");
        var frontier = new int[length];
        // Sums over blocks of the frontier, so that a pick does not read all of it.
        var tree = new long[length + 1];
        long total = 0;
        void Change(int position, long by)
        {
            total += by;
            for (int i = position + 1; i <= length; i += i & -i) tree[i] += by;
        }

        for (int i = 0; i < length; i++)
        {
            frontier[i] = _trainingNodes[random.Next(_trainingNodes.Length)];
            Change(i, _frontierWeights[frontier[i]]);
        }

        int top = 1;
        while (top * 2 <= length) top *= 2;
        for (int drawn = length; drawn < _size && total > 0; drawn++)
        {
            long left = (long)(random.NextDouble() * total);
            int position = 0;
            for (int block = top; block > 0; block /= 2)
            {
                if (position + block > length || tree[position + block] > left) continue;
                position += block;
                left -= tree[position];
            }

            int next = RandomNeighbor(frontier[position], random);
            nodes.Add(next);
            Change(position, _frontierWeights[next] - (long)_frontierWeights[frontier[position]]);
            frontier[position] = next;
        }

        nodes.UnionWith(frontier);
    }

    // The first entry whose cumulated chance is above a random share of the total.
    private int Pick(Random random)
    {
        double share = random.NextDouble() * _cumulated[_cumulated.Length - 1];
        int low = 0, high = _cumulated.Length - 1;
        while (low < high)
        {
            int middle = (low + high) / 2;
            if (_cumulated[middle] > share) high = middle;
            else low = middle + 1;
        }

        return low;
    }

    private static double[] Cumulated(IEnumerable<double> chances)
    {
        double sum = 0.0;
        return chances.Select(chance => sum += chance).ToArray();
    }

    private void RequireConnections(double[] cumulated)
    {
        if (cumulated.Length > 0 && cumulated[cumulated.Length - 1] > 0.0) return;
        throw new InvalidOperationException(
            $"{nameof(GraphSubgraphMethod)}.{Method} chooses by connections, but the training nodes have none. "
            + $"{nameof(GraphSubgraphMethod.RandomWalks)} works without.");
    }
}
