namespace AiDotNet.Enums;

/// <summary>
/// Which part of a graph each training step uses.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A small graph fits into every step as a whole. For a large one, pick a sampler that takes a
/// part of it at a time: <see cref="Neighbors"/> is a good first choice.</para>
/// </remarks>
public enum GraphSamplerType
{
    /// <summary>The whole graph, or a batch of whole graphs when there are several.</summary>
    WholeGraph = 0,

    /// <summary>A batch of nodes and a limited number of different neighbours of each (Hamilton et al. 2017).</summary>
    Neighbors = 1,

    /// <summary>
    /// A batch of nodes and a fixed number of neighbours of each, drawn as the program of the GraphSAGE authors does: a node
    /// with few neighbours uses some of them more than once. Training nodes without neighbours are left out.
    /// </summary>
    NeighborsWithRepeats = 2,

    /// <summary>One or more groups of closely connected nodes (Cluster-GCN, Chiang et al. 2019).</summary>
    Clusters = 3,

    /// <summary>
    /// A random part of the graph, with weights that correct for how often each node and connection is drawn (GraphSAINT,
    /// Zeng et al. 2020).
    /// </summary>
    RandomSubgraph = 4,

    /// <summary>The parts that your own <see cref="AiDotNet.Interfaces.IGraphSampler"/> returns.</summary>
    Custom = 5,
}
