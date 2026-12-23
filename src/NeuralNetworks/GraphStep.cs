namespace AiDotNet.NeuralNetworks;

/// <summary>
/// One graph with its labels, as a training step takes it: a whole graph, several joined ones or a sampled part.
/// </summary>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphStep<T>(Tensor<T> features, Tensor<T> graph, Tensor<T> labels, int[]? labelledRows, int[] sizes)
{
    /// <summary>[nodes, features].</summary>
    internal Tensor<T> Features { get; } = features;

    /// <summary>[nodes, nodes].</summary>
    internal Tensor<T> Graph { get; } = graph;

    /// <summary>[nodes, outputs], or one row for each graph.</summary>
    internal Tensor<T> Labels { get; } = labels;

    /// <summary>The nodes whose labels count, or null for all of them.</summary>
    internal int[]? LabelledRows { get; } = labelledRows;

    /// <summary>The number of nodes of each graph joined into this one.</summary>
    internal int[] Sizes { get; } = sizes;

    /// <summary>Whether the rows of the graph list the nodes each node collects from, whatever the layers' direction.</summary>
    internal bool IsDirected { get; init; }

    /// <summary>[labelled rows, 1]: the loss is the weighted sum of the rows' losses, or their mean when this is null.</summary>
    internal Tensor<T>? RowWeights { get; init; }

    /// <summary>The larger graph that the layers scale before this part is cut out of it, or null to scale the part itself.</summary>
    internal GraphStepSource<T>? Source { get; init; }
}

/// <summary>Where a sampled part of a graph comes from.</summary>
/// <param name="graph">The larger graph, [all nodes, all nodes]; its rows list the nodes each node collects from.</param>
/// <param name="nodes">The rows of the larger graph that are in the part, in the part's order.</param>
/// <param name="edges">The connections of the larger graph.</param>
/// <param name="corrections">What each of these connections is multiplied by after the scaling.</param>
/// <param name="degrees">[nodes, 1]: the summed connection weights of each node in the larger graph.</param>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphStepSource<T>(Tensor<T> graph, GraphEdges<T> edges, int[] nodes, double[] corrections, Tensor<T> degrees)
{
    internal Tensor<T> Graph { get; } = graph;

    internal Tensor<T> Degrees { get; } = degrees;

    /// <summary>[values, 1].</summary>
    internal static Tensor<T> Column(IEnumerable<double> values)
    {
        var column = ConversionsHelper.FromDoubles<T>(values.ToArray());
        return new Tensor<T>([column.Length, 1], new Vector<T>(column));
    }

    /// <summary>The part of a scaled larger graph, corrected.</summary>
    internal Tensor<T> Cut(Tensor<T> scaled)
    {
        var connections = GraphEdges<T>.Of(scaled);
        return GraphEdges<T>.Matrix(nodes.Length, connections.Between(nodes).Select(connection =>
        {
            // A connection that the layer added, such as a self-loop, has no correction.
            double correction = edges.EdgeOf(nodes[connection.Row], nodes[connection.Column]) is { } edge ? corrections[edge] : 1.0;
            return (connection.Row, connection.Column, connections.Weights[connection.Edge] * correction);
        }).ToList());
    }
}
