namespace AiDotNet.Enums;

/// <summary>
/// How <see cref="GraphSamplerType.RandomSubgraph"/> chooses the nodes of a part of the graph (GraphSAINT, Zeng et al. 2020).
/// All connections between the chosen nodes are kept.
/// </summary>
public enum GraphSubgraphMethod
{
    /// <summary>Training nodes, those with more connections more often.</summary>
    Nodes = 0,

    /// <summary>Both ends of random connections, those between nodes with few connections more often.</summary>
    Edges = 1,

    /// <summary>The nodes on random walks that start at training nodes.</summary>
    RandomWalks = 2,

    /// <summary>
    /// A set of nodes that moves through the graph: again and again one of them, more often one with many connections, is
    /// replaced by one of its neighbours.
    /// </summary>
    Frontier = 3,
}
