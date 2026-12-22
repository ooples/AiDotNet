using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Which graph a graph network runs on: the one the caller set, the one a clone or a loaded copy holds in its layers,
/// or the fully connected graph that stands for "no graph was set".
/// </summary>
/// <remarks>
/// The graph layers persist their adjacency, so a copied network finds the caller's graph there. A fully connected
/// graph found in a layer counts as "no graph", because that is exactly what no graph means for these networks; it can
/// then follow the size of the next input.
/// </remarks>
internal static class GraphModelGraph<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Throws unless the adjacency is [nodes, nodes], or [batch, nodes, nodes] with one graph per batch item.</summary>
    internal static void RequireSquare(Tensor<T> adjacency, string parameterName)
    {
        if (adjacency is null) throw new ArgumentNullException(parameterName);
        if (adjacency.Rank is not (2 or 3) || adjacency.Shape[adjacency.Rank - 1] != adjacency.Shape[adjacency.Rank - 2])
        {
            throw new ArgumentException(
                $"The adjacency matrix must be square, [nodes, nodes] or [batch, nodes, nodes]; got [{string.Join(", ", adjacency.Shape.ToArray())}].",
                parameterName);
        }
    }

    /// <summary>Installs the graph on every graph layer.</summary>
    internal static void Install(IEnumerable<ILayer<T>> layers, Tensor<T> graph)
    {
        foreach (var layer in layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(graph);
        }
    }

    /// <summary>The caller's graph held by the layers of a copied network, or null when they hold none.</summary>
    internal static Tensor<T>? HeldByLayers(IEnumerable<ILayer<T>> layers, Tensor<T>? automaticGraph)
    {
        foreach (var layer in layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer && graphLayer.GetAdjacencyMatrix() is { } held)
                return ReferenceEquals(held, automaticGraph) || IsFullyConnected(held) ? null : held;
        }

        return null;
    }

    /// <summary>Throws when the graph the caller set does not cover the input's nodes.</summary>
    internal static void RequireNodeCount(Tensor<T> graph, int numNodes)
    {
        int graphNodes = graph.Shape[graph.Rank - 1];
        if (graphNodes != numNodes)
        {
            throw new ArgumentException(
                $"The input has {numNodes} nodes but the graph set through SetAdjacencyMatrix covers {graphNodes}. "
                + "Set the graph that belongs to this input before calling Predict or Train.");
        }
    }

    internal static Tensor<T> FullyConnected(int numNodes)
    {
        var graph = new Tensor<T>([numNodes, numNodes]);
        graph.Fill(NumOps.One);
        return graph;
    }

    private static bool IsFullyConnected(Tensor<T> graph)
    {
        if (graph.Rank != 2) return false;
        var values = graph.ToVector().ToArray();
        return Array.TrueForAll(values, value => NumOps.Equals(value, NumOps.One));
    }
}
