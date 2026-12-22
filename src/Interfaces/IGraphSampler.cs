using AiDotNet.Data.Structures;

namespace AiDotNet.Interfaces;

/// <summary>
/// Your own way to split a graph into training steps.
/// </summary>
/// <remarks>
/// <para>
/// Set it as <c>GraphTrainingOptions.CustomSampler</c> together with <c>Sampler = GraphSamplerType.Custom</c>. The nodes are
/// those of the training graph: without the held-out nodes when they are hidden, and numbered from 0 again.
/// </para>
/// <para><b>For Beginners:</b> Implement this only when none of the built-in samplers fits.</para>
/// </remarks>
/// <example>
/// <code>
/// // Each step learns from one node and its direct neighbours.
/// public class OneNodeSampler : IGraphSampler
/// {
///     public IEnumerable&lt;GraphSample&gt; SampleEpoch(
///         GraphTopology graph, IReadOnlyList&lt;int&gt; trainingNodes, int epoch, Random random)
///     {
///         foreach (int node in trainingNodes)
///             yield return new GraphSample(graph.GetNeighbors(node).Append(node).Distinct().ToList(), [node]);
///     }
/// }
/// </code>
/// </example>
public interface IGraphSampler
{
    /// <summary>Returns the steps of one epoch, in order.</summary>
    /// <param name="graph">The connections of the training graph.</param>
    /// <param name="trainingNodes">The nodes whose labels may be learned from.</param>
    /// <param name="epoch">The epoch, counted from 0.</param>
    /// <param name="random">Random numbers that depend on the seed and the epoch only, so that a run can be repeated.</param>
    IEnumerable<GraphSample> SampleEpoch(GraphTopology graph, IReadOnlyList<int> trainingNodes, int epoch, Random random);
}
