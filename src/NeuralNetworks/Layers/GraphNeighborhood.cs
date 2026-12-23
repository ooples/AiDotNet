using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>A graph layer that knows which neighbours a node collects from.</summary>
internal interface IDirectedGraphLayer
{
    /// <summary>
    /// How the layer reads the graph it is given. The graph of a training step (<see cref="GraphStepAdjacency{T}"/>) is
    /// used as it is: the network has already turned it.
    /// </summary>
    GraphAggregationDirection AggregationDirection { get; }

    /// <summary>Whether a neighbour with weight 2 is the same to the layer as the same neighbour twice.</summary>
    bool CountsWeights { get; }
}

/// <summary>
/// Combines the features of a node's neighbours with operations the gradient tape records.
/// </summary>
/// <remarks>
/// The features are [batch, nodes, features] and the adjacency is [batch, rows, nodes]: row r collects from every node with
/// a nonzero entry. The rows are usually the nodes themselves, or whole graphs when a graph is reduced to one row. A sparse
/// adjacency, [nodes, nodes], is one graph for the whole batch: the features then move along its connections only.
/// </remarks>
/// <typeparam name="T">The numeric type of the features.</typeparam>
internal static class GraphNeighborhood<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    /// <summary>Equal for layers that need the same graph of a training step.</summary>
    internal static object PreparationKey(IGraphConvolutionLayer<T> layer) => layer switch
    {
        IGraphPreparingLayer<T> preparing => preparing.PreparationKey,
        IDirectedGraphLayer directed => directed.AggregationDirection,
        _ => GraphAggregationDirection.EdgeTargets,
    };

    /// <summary>Whether a layer takes a sparse graph; the other graph layers read a dense matrix.</summary>
    internal static bool ReadsEdges(IGraphConvolutionLayer<T> layer)
        => layer is GraphConvolutionalLayer<T> or GraphSAGELayer<T> or GraphIsomorphismLayer<T> or GraphAttentionLayer<T>;

    /// <summary>The graph a layer aggregates over.</summary>
    /// <param name="layer">The graph layer.</param>
    /// <param name="graph">The graph as the caller gave it.</param>
    /// <param name="isDirected">Whether its rows already list the nodes each node collects from.</param>
    internal static Tensor<T> Prepare(IGraphConvolutionLayer<T> layer, Tensor<T> graph, bool isDirected) => layer switch
    {
        IGraphPreparingLayer<T> preparing => preparing.PrepareGraph(graph, isDirected),
        IDirectedGraphLayer directed when !isDirected => Directed(graph, directed.AggregationDirection),
        _ => graph,
    };

    /// <summary>The graph whose row i lists the nodes that node i collects from.</summary>
    /// <param name="adjacency">[nodes, nodes] or [batch, nodes, nodes], with entry [i, j] for an edge from i to j.</param>
    /// <param name="direction">Which end of an edge collects.</param>
    internal static Tensor<T> Directed(Tensor<T> adjacency, GraphAggregationDirection direction)
    {
        if (direction == GraphAggregationDirection.EdgeTargets) return adjacency;
        if (adjacency is SparseTensor<T>) return GraphEdges<T>.Of(adjacency).Directed(direction).ToTensor();
        var reversed = Engine.TensorPermute(adjacency, adjacency.Rank == 3 ? new[] { 0, 2, 1 } : new[] { 1, 0 }).Contiguous();
        if (direction == GraphAggregationDirection.EdgeSources) return reversed;

        // The larger weight only where both directions exist: next to a missing edge a negative weight is smaller than 0.
        return Engine.TensorWhere(
            Engine.TensorEquals(adjacency, NumOps.Zero), reversed,
            Engine.TensorWhere(Engine.TensorEquals(reversed, NumOps.Zero), adjacency, Engine.TensorMax(adjacency, reversed)));
    }

    /// <summary>The summed connection weights of each row, [batch, rows, 1].</summary>
    internal static Tensor<T> Degrees(Tensor<T> adjacency)
        => GraphStepAdjacency<T>.Degrees is { } degrees
            ? Engine.Reshape(degrees, [1, degrees.Shape[0], 1])
            : adjacency is SparseTensor<T> ? GraphEdges<T>.Of(adjacency).DegreeColumn
            : Engine.ReduceSum(adjacency, [2], keepDims: true);

    /// <summary>The graph a layer runs on, for the features it is given.</summary>
    /// <remarks>
    /// Outside a training step a dense graph with few connections is turned into its edges. Under a gradient tape it stays
    /// dense, because the caller may want the gradient of the matrix, which also has one where there is no connection.
    /// </remarks>
    internal static Tensor<T> InUse(Tensor<T> graph)
        => GraphStepAdjacency<T>.IsStepData(graph) || AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is not null
            || (GraphMode.IsActive && !GraphMode.IsInferenceTrace)
                ? graph
                : GraphEdges<T>.Compact(graph);

    /// <summary>The graph as [batch, nodes, nodes]; a sparse one serves every graph of the batch as it is.</summary>
    internal static Tensor<T> ForBatch(Tensor<T> graph, int batchSize)
    {
        if (graph.Rank != 2 || graph is SparseTensor<T>) return graph;
        var single = Engine.Reshape(graph, [1, graph.Shape[0], graph.Shape[1]]);
        return batchSize == 1 ? single : Engine.TensorTile(single, [batchSize, 1, 1]);
    }

    /// <summary>The graph with 1 added to each node's connection with itself; the graph as <see cref="ForBatch"/> gives it.</summary>
    internal static Tensor<T> WithSelfLoops(Tensor<T> adjacency)
    {
        if (adjacency is SparseTensor<T>) return GraphEdges<T>.Of(adjacency).WithSelfLoops(1.0).ToTensor();
        int nodes = adjacency.Shape[1];
        return Engine.TensorAdd(adjacency, Engine.TensorTile(
            Engine.Reshape(Engine.TensorEye<T>(nodes), [1, nodes, nodes]), [adjacency.Shape[0], 1, 1]));
    }

    /// <summary>The sum over the neighbours, weighted by the adjacency; zero for a row without any.</summary>
    internal static Tensor<T> Sum(Tensor<T> input, Tensor<T> adjacency)
    {
        if (adjacency is not SparseTensor<T>) return Engine.BatchMatMul(adjacency, input);
        var edges = GraphEdges<T>.Of(adjacency);
        if (edges.Neighbors.Length == 0) return Engine.TensorMultiplyScalar(input, NumOps.Zero);
        var messages = Engine.TensorIndexSelect(input, edges.SourceIndices, 1);
        if (!edges.HasOnlyOnes) messages = Engine.TensorMultiply(messages, edges.WeightRow);
        return Engine.ScatterAdd(messages, edges.TargetIndices, dim: 1, outputSize: edges.NodeCount);
    }

    /// <summary>The mean over the neighbours, weighted by the adjacency; zero for a row without any.</summary>
    internal static Tensor<T> Mean(Tensor<T> input, Tensor<T> adjacency)
    {
        // Only an isolated node divides by 1. Clamping the sum at 1 would also catch fractional edge weights
        // that sum to less than 1, whose neighbourhood would then not be averaged.
        var degrees = Degrees(adjacency);
        var divisor = Engine.TensorAdd(degrees, Engine.TensorEquals(degrees, NumOps.Zero));
        return Engine.TensorDivide(Sum(input, adjacency), Engine.TensorTile(divisor, [1, 1, input.Shape[2]]));
    }

    /// <summary>The largest value of each feature over the neighbours; zero for a row without any.</summary>
    internal static Tensor<T> Max(Tensor<T> input, Tensor<T> adjacency)
    {
        if (adjacency is SparseTensor<T>) return MaxOverEdges(input, GraphEdges<T>.Of(adjacency));
        int batchSize = input.Shape[0];
        int nodes = input.Shape[1];
        int features = input.Shape[2];
        int rows = adjacency.Shape[1];

        // [batch, rows, nodes, features]
        var candidates = Engine.TensorTile(Engine.Reshape(input, [batchSize, 1, nodes, features]), [1, rows, 1, 1]);
        var edges = Engine.Reshape(adjacency, [batchSize, rows, nodes, 1]);
        var zero = new Tensor<T>(edges._shape);
        zero.Fill(NumOps.Zero);
        var isNeighbor = Engine.TensorTile(Engine.TensorGreaterThan(edges, zero), [1, 1, 1, features]);
        var excluded = new Tensor<T>(candidates._shape);
        excluded.Fill(NumOps.MinValue);
        var largest = Engine.ReduceMax(Engine.TensorWhere(isNeighbor, candidates, excluded), [2], keepDims: false, out _);

        // A row with no neighbour has every candidate masked, so its max is the MinValue fill. An empty neighbourhood
        // aggregates to zero (PyG / DGL). MinValue is finite, so MinValue * 0 is 0 and not NaN.
        var hasNeighbor = Engine.TensorTile(
            Engine.TensorGreaterThan(Engine.ReduceMax(adjacency, [2], keepDims: true), NumOps.Zero), [1, 1, features]);
        return Engine.TensorMultiply(largest, hasNeighbor);
    }

    // As above, only connections with a positive weight count.
    private static Tensor<T> MaxOverEdges(Tensor<T> input, GraphEdges<T> edges)
    {
        var targets = edges.Targets();
        var counted = Enumerable.Range(0, targets.Length).Where(edge => edges.Weights[edge] > 0.0).ToArray();
        if (counted.Length == 0) return Engine.TensorMultiplyScalar(input, NumOps.Zero);

        // The largest values of the nodes that have neighbours, put into the rows of those nodes; the other rows stay 0.
        var nodes = counted.Select(edge => targets[edge]).Distinct().ToArray();
        var places = new int[edges.NodeCount];
        for (int place = 0; place < nodes.Length; place++) places[nodes[place]] = place;
        var candidates = Engine.TensorIndexSelect(
            input, new Tensor<int>(Array.ConvertAll(counted, edge => edges.Neighbors[edge]), [counted.Length]), 1);
        var largest = Engine.ScatterMax(
            candidates, new Tensor<int>(Array.ConvertAll(counted, edge => places[targets[edge]]), [counted.Length]), out _,
            dim: 1, outputSize: nodes.Length);
        return Engine.ScatterAdd(largest, new Tensor<int>(nodes, [nodes.Length]), dim: 1, outputSize: edges.NodeCount);
    }
}
