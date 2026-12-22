using AiDotNet.Data.Structures;

namespace AiDotNet.Interfaces;

/// <summary>
/// Your own way to divide the nodes of a graph into the clusters that <c>GraphSamplerType.Clusters</c> trains on.
/// </summary>
/// <remarks>
/// <para>
/// Set it as <c>GraphTrainingOptions.Clusterer</c>. It runs once for each build and is not saved with the model, which
/// predicts without clusters.
/// </para>
/// <para><b>For Beginners:</b> A good division puts nodes that are connected to each other into the same cluster and keeps
/// the clusters about equally large.</para>
/// </remarks>
public interface IGraphClusterer
{
    /// <summary>Gives each node a cluster.</summary>
    /// <param name="graph">The connections of the training graph, without labels.</param>
    /// <param name="clusterCount">The number of clusters asked for.</param>
    /// <param name="random">Random numbers that depend on the seed only.</param>
    /// <returns>One number for each node, from 0 to <paramref name="clusterCount"/> - 1. A cluster may stay empty.</returns>
    IReadOnlyList<int> AssignClusters(GraphTopology graph, int clusterCount, Random random);
}
