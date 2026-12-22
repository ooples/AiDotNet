namespace AiDotNet.Data.Structures;

/// <summary>
/// The connections of a graph without its features or labels: for each node, the nodes it collects from.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This is what your own graph sampler or clustering method gets to see. Nodes are numbered
/// from 0.</para>
/// </remarks>
public sealed class GraphTopology
{
    private readonly int[] _starts;
    private readonly int[] _sources;

    /// <summary>Creates a topology from a list of connections.</summary>
    /// <param name="nodeCount">The number of nodes.</param>
    /// <param name="targets">For each connection, the node that collects.</param>
    /// <param name="sources">For each connection, the node it collects from.</param>
    public GraphTopology(int nodeCount, IReadOnlyList<int> targets, IReadOnlyList<int> sources)
    {
        if (nodeCount < 0) throw new ArgumentOutOfRangeException(nameof(nodeCount));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (sources is null) throw new ArgumentNullException(nameof(sources));
        if (targets.Count != sources.Count)
            throw new ArgumentException($"There are {targets.Count} targets but {sources.Count} sources.", nameof(sources));

        NodeCount = nodeCount;
        _starts = new int[nodeCount + 1];
        for (int i = 0; i < targets.Count; i++)
        {
            if (targets[i] < 0 || targets[i] >= nodeCount || sources[i] < 0 || sources[i] >= nodeCount)
            {
                throw new ArgumentException(
                    $"Connection {i} is between nodes {targets[i]} and {sources[i]}, but the nodes are numbered 0 to {nodeCount - 1}.",
                    nameof(targets));
            }

            _starts[targets[i] + 1]++;
        }

        for (int node = 0; node < nodeCount; node++) _starts[node + 1] += _starts[node];
        var next = (int[])_starts.Clone();
        _sources = new int[targets.Count];
        for (int i = 0; i < targets.Count; i++) _sources[next[targets[i]]++] = sources[i];
    }

    /// <summary>Gets the number of nodes.</summary>
    public int NodeCount { get; }

    /// <summary>Gets the number of connections.</summary>
    public int EdgeCount => _sources.Length;

    /// <summary>The nodes that a node collects from.</summary>
    /// <param name="node">The node's number.</param>
    public IReadOnlyList<int> GetNeighbors(int node)
    {
        if (node < 0 || node >= NodeCount) throw new ArgumentOutOfRangeException(nameof(node));
        return new ArraySegment<int>(_sources, _starts[node], _starts[node + 1] - _starts[node]);
    }
}
