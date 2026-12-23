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
        Tensor<T>? dense = null;
        foreach (var layer in layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(GraphNeighborhood<T>.ReadsEdges(graphLayer) ? graph : dense ??= GraphEdges<T>.Dense(graph));
        }
    }

    /// <summary>The caller's graph held by the layers of a copied network, or null when they hold none.</summary>
    internal static Tensor<T>? HeldByLayers(IEnumerable<ILayer<T>> layers, Tensor<T>? automaticGraph)
        => HeldByLayers(layers, automaticGraph, IsFullyConnected);

    /// <summary>The caller's graph held by the layers of a copied network, or null when they hold none.</summary>
    /// <param name="layers">The network's layers.</param>
    /// <param name="automaticGraph">The graph the network itself installs when the caller set none.</param>
    /// <param name="standsForNone">Whether a graph equals the one that network would install.</param>
    internal static Tensor<T>? HeldByLayers(IEnumerable<ILayer<T>> layers, Tensor<T>? automaticGraph, Func<Tensor<T>, bool> standsForNone)
    {
        foreach (var layer in layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer && graphLayer.GetAdjacencyMatrix() is { } held)
                return ReferenceEquals(held, automaticGraph) || standsForNone(held) ? null : held;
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

    /// <summary>
    /// The training step of a graph network. A dense graph and its choice of labelled rows are data of the step, so a
    /// compiled step replays with the current ones instead of those it was traced with; a sparse graph and its rows are
    /// constants, and the step is only replayed for the same ones.
    /// </summary>
    internal static AiDotNet.Training.TrainingObjective<T> Objective(
        IReadOnlyList<ILayer<T>> layers,
        Func<IReadOnlyList<Tensor<T>>> parameters,
        Tensor<T> features,
        Tensor<T> graph,
        Tensor<T> target,
        int[]? labelledRows,
        Func<Tensor<T>, Tensor<T>> forward,
        AiDotNet.LossFunctions.LossFunctionBase<T> loss,
        GraphStep<T>? sample = null)
    {
        var data = new List<Tensor<T>> { features };
        // On a sparse graph the labelled rows are picked by their numbers, else by a matrix that is data of the step.
        var rowIndices = labelledRows is not null && GraphEdges<T>.Compact(graph) is SparseTensor<T> sparse
            ? GraphEdges<T>.Of(sparse).RowIndices(labelledRows)
            : null;
        if (labelledRows is null)
        {
            data.Add(target);
        }
        else
        {
            data.Add(AiDotNetEngine.Current.TensorIndexSelect(target, new Tensor<int>(labelledRows, [labelledRows.Length]), 0));
            if (rowIndices is null) data.Add(RowSelection(labelledRows, target.Shape[0]));
        }

        int weights = data.Count;
        if (sample?.RowWeights is { } rowWeights) data.Add(rowWeights);
        bool isWeighted = data.Count > weights;
        var graphs = new GraphStepGraphs<T>(layers, graph, sample, data);
        return new AiDotNet.Training.TrainingObjective<T>(
            data,
            step =>
            {
                using var stepGraphs = graphs.Install(step);
                var prediction = forward(step[0]);
                if (rowIndices is not null)
                    prediction = AiDotNetEngine.Current.TensorIndexSelect(prediction, rowIndices, 0);
                else if (labelledRows is not null)
                    prediction = AiDotNetEngine.Current.TensorMatMul(step[2], prediction);
                return isWeighted
                    ? GraphRowLosses<T>.WeightedSum(loss, prediction, step[1], step[weights])
                    : loss.ComputeTapeLoss(prediction, step[1]);
            })
        {
            Parameters = parameters,
            Constants = rowIndices is null ? graphs.Constants : [.. graphs.Constants, rowIndices],
            EagerReason = graphs.EagerReason,
            AfterStep = () => Install(layers, graph),
        };
    }

    /// <summary>
    /// The graph whose rows list the nodes each node collects from, for a sampler that follows one direction.
    /// </summary>
    internal static Tensor<T> ForSampling(IEnumerable<ILayer<T>> layers, Tensor<T> graph)
    {
        var directions = layers.OfType<IGraphConvolutionLayer<T>>().Select(GraphStepGraphs<T>.DirectionOf).Distinct().ToList();
        if (directions.Count > 1)
        {
            throw new NotSupportedException(
                "Sampled neighbours follow one direction, but the graph layers use different ones. Train on the whole graph, or "
                + "use the same direction in every layer.");
        }

        return directions.Count == 0 ? graph : GraphNeighborhood<T>.Directed(graph, directions[0]);
    }

    /// <summary>The number of graph layers, which is how many hops away a node still counts.</summary>
    internal static int GraphLayerCount(IEnumerable<ILayer<T>> layers) => layers.Count(layer => layer is IGraphConvolutionLayer<T>);

    /// <summary>Whether every graph layer takes a neighbour with weight 2 as the same neighbour twice.</summary>
    internal static bool CountsWeights(IEnumerable<ILayer<T>> layers)
        => layers.OfType<IGraphConvolutionLayer<T>>().All(layer => layer is IDirectedGraphLayer { CountsWeights: true });

    /// <summary>The rows a mask selects, in order.</summary>
    internal static int[]? LabelledRows(bool[]? mask, Tensor<T> labels)
    {
        if (mask is null) return null;
        if (labels.Rank != 2 || mask.Length != labels.Shape[0])
            throw new ArgumentException("The training mask must contain one entry per labeled node.", nameof(mask));
        var rows = Enumerable.Range(0, mask.Length).Where(row => mask[row]).ToArray();
        if (rows.Length == 0)
            throw new ArgumentException("The training mask selects no nodes, so there is nothing to learn from.", nameof(mask));
        return rows;
    }

    /// <summary>One graph whose blocks are the given [nodes, nodes] graphs, with no connection between them.</summary>
    internal static Tensor<T> JoinBlocks(IReadOnlyList<Tensor<T>> graphs)
    {
        return graphs.Count == 1 ? graphs[0] : GraphEdges<T>.Join(graphs.Select(GraphEdges<T>.Of).ToList()).ToTensor();
    }

    /// <summary>The share of rows whose highest score is on the labelled class, over the chosen rows.</summary>
    internal static double Accuracy(Tensor<T> scores, Tensor<T> labels, bool[]? rows)
    {
        if (scores.Rank != 2 || labels.Rank != 2 || scores.Shape[0] != labels.Shape[0] || scores.Shape[1] != labels.Shape[1])
        {
            throw new ArgumentException(
                $"The labels must have the shape of the predictions, [{string.Join(", ", scores.Shape.ToArray())}]; "
                + $"got [{string.Join(", ", labels.Shape.ToArray())}].", nameof(labels));
        }

        if (rows is not null && rows.Length != scores.Shape[0])
            throw new ArgumentException("The mask must contain one entry per row of predictions.", nameof(rows));

        var engine = AiDotNetEngine.Current;
        var predicted = engine.TensorArgMax(scores, 1).ToVector().ToArray();
        var actual = engine.TensorArgMax(labels, 1).ToVector().ToArray();
        var chosen = Enumerable.Range(0, predicted.Length).Where(row => rows is null || rows[row]).ToArray();
        return chosen.Length == 0 ? 0.0 : (double)chosen.Count(row => predicted[row] == actual[row]) / chosen.Length;
    }

    /// <summary>The loss as training computes it, without recording a step.</summary>
    internal static T LossOf(ILossFunction<T> loss, Tensor<T> predictions, Tensor<T> labels)
        => loss is AiDotNet.LossFunctions.LossFunctionBase<T> tapeLoss
            ? tapeLoss.ComputeTapeLoss(predictions, labels).ToVector()[0]
            : loss.CalculateLoss(predictions.ToVector(), labels.ToVector());

    // [selected, nodes] with a single 1 per row: multiplying by it picks the rows with a recorded operation.
    internal static Tensor<T> RowSelection(int[] rows, int nodeCount)
    {
        var values = new T[checked(rows.Length * nodeCount)];
        for (int i = 0; i < values.Length; i++) values[i] = NumOps.Zero;
        for (int i = 0; i < rows.Length; i++) values[(i * nodeCount) + rows[i]] = NumOps.One;
        return new Tensor<T>([rows.Length, nodeCount], new Vector<T>(values));
    }

    internal static Tensor<T> FullyConnected(int numNodes)
    {
        var graph = new Tensor<T>([numNodes, numNodes]);
        graph.Fill(NumOps.One);
        return graph;
    }

    /// <summary>A graph in which each node sees itself only, with or without the self-loops that the layers add.</summary>
    internal static Tensor<T> Unconnected(int numNodes, bool layersAddSelfLoops)
    {
        if (!layersAddSelfLoops) return AiDotNetEngine.Current.TensorEye<T>(numNodes);
        var graph = new Tensor<T>([numNodes, numNodes]);
        graph.Fill(NumOps.Zero);
        return graph;
    }

    /// <summary>Whether a graph is the one <see cref="Unconnected"/> returns.</summary>
    internal static bool IsUnconnected(Tensor<T> graph, bool layersAddSelfLoops)
    {
        if (graph.Rank != 2 || graph.Shape[0] != graph.Shape[1]) return false;
        int nodes = graph.Shape[0];
        var values = GraphEdges<T>.Dense(graph).ToVector().ToArray();
        T zero = NumOps.Zero, diagonal = layersAddSelfLoops ? zero : NumOps.One;
        for (int i = 0; i < values.Length; i++)
        {
            if (!EqualityComparer<T>.Default.Equals(values[i], i % (nodes + 1) == 0 ? diagonal : zero)) return false;
        }

        return true;
    }

    private static bool IsFullyConnected(Tensor<T> graph)
    {
        if (graph.Rank != 2 || graph is SparseTensor<T>) return false;
        var values = graph.ToVector().ToArray();
        T one = NumOps.One;
        return Array.TrueForAll(values, value => EqualityComparer<T>.Default.Equals(value, one));
    }
}
