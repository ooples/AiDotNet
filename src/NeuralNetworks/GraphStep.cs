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
/// <param name="corrections">[nodes, nodes]: what each scaled connection of the part is multiplied by.</param>
/// <param name="degrees">[nodes, 1]: the summed connection weights of each node in the larger graph.</param>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphStepSource<T>(Tensor<T> graph, int[] nodes, Tensor<T> corrections, Tensor<T> degrees)
{
    internal Tensor<T> Graph { get; } = graph;

    internal Tensor<T> Corrections { get; } = corrections;

    internal Tensor<T> Degrees { get; } = degrees;

    /// <summary>The source of a part whose connections are corrected for how often they are drawn.</summary>
    /// <param name="graph">The larger graph.</param>
    /// <param name="edges">Its connections.</param>
    /// <param name="nodes">The nodes of the part.</param>
    /// <param name="edgeCorrections">A factor for each connection of the larger graph.</param>
    /// <param name="weightSums">The summed connection weights of each node of the larger graph.</param>
    internal static GraphStepSource<T> Create(Tensor<T> graph, GraphEdges<T> edges, int[] nodes, double[] edgeCorrections, double[] weightSums)
    {
        // 1 where there is no connection, such as for a self-loop that a layer adds.
        var corrections = Enumerable.Repeat(1.0, checked(nodes.Length * nodes.Length)).ToArray();
        foreach (var (row, column, edge) in edges.Between(nodes)) corrections[(row * nodes.Length) + column] = edgeCorrections[edge];
        return new GraphStepSource<T>(
            graph, nodes, new Tensor<T>([nodes.Length, nodes.Length], new Vector<T>(ConversionsHelper.FromDoubles<T>(corrections))),
            Column(nodes.Select(node => weightSums[node])));
    }

    /// <summary>[values, 1].</summary>
    internal static Tensor<T> Column(IEnumerable<double> values)
    {
        var column = ConversionsHelper.FromDoubles<T>(values.ToArray());
        return new Tensor<T>([column.Length, 1], new Vector<T>(column));
    }

    /// <summary>The part of a scaled larger graph, corrected.</summary>
    internal Tensor<T> Cut(Tensor<T> scaled)
    {
        var engine = AiDotNetEngine.Current;
        var rows = new Tensor<int>(nodes, [nodes.Length]);
        return engine.TensorMultiply(engine.TensorIndexSelect(engine.TensorIndexSelect(scaled, rows, 0), rows, 1), Corrections);
    }
}
