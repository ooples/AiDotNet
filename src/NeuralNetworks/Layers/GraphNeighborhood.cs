using AiDotNet.Enums;
using AiDotNet.Interfaces;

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
/// a nonzero entry. The rows are usually the nodes themselves, or whole graphs when a graph is reduced to one row.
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
            : Engine.ReduceSum(adjacency, [2], keepDims: true);

    /// <summary>The mean over the neighbours, weighted by the adjacency; zero for a row without any.</summary>
    internal static Tensor<T> Mean(Tensor<T> input, Tensor<T> adjacency)
    {
        // Only an isolated node divides by 1. Clamping the sum at 1 would also catch fractional edge weights
        // that sum to less than 1, whose neighbourhood would then not be averaged.
        var degrees = Degrees(adjacency);
        var divisor = Engine.TensorAdd(degrees, Engine.TensorEquals(degrees, NumOps.Zero));
        return Engine.TensorDivide(Engine.BatchMatMul(adjacency, input), Engine.TensorTile(divisor, [1, 1, input.Shape[2]]));
    }

    /// <summary>The largest value of each feature over the neighbours; zero for a row without any.</summary>
    internal static Tensor<T> Max(Tensor<T> input, Tensor<T> adjacency)
    {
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
}
