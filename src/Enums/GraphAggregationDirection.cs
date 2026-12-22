namespace AiDotNet.Enums;

/// <summary>
/// Which neighbours a graph network's node collects from, for an edge from i to j stored as adjacency[i, j].
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> In a citation graph an edge says "paper i cites paper j". A node can learn from the papers it
/// cites, from the papers that cite it, or from both. For a graph whose edges go both ways the choice makes no difference.
/// </para>
/// </remarks>
public enum GraphAggregationDirection
{
    /// <summary>An edge counts both ways. If its two directions have different weights, the larger one is used.</summary>
    Both = 0,

    /// <summary>A node collects from the nodes its edges point to.</summary>
    EdgeTargets = 1,

    /// <summary>A node collects from the nodes that point at it, as PyTorch Geometric does by default.</summary>
    EdgeSources = 2,
}
