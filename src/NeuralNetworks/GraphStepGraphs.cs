using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The graphs of one training step as step data: one for each direction the graph layers use, turned before the step, so
/// that a compiled step reads each step's own.
/// </summary>
/// <typeparam name="T">The numeric type of the graphs.</typeparam>
internal sealed class GraphStepGraphs<T>
{
    private readonly IReadOnlyList<ILayer<T>> _layers;
    private readonly List<GraphAggregationDirection> _directions;
    private readonly int _first;

    /// <summary>Appends the graphs to the step's data.</summary>
    /// <param name="layers">The network's layers.</param>
    /// <param name="graph">The graph as the caller gave it.</param>
    /// <param name="isDirected">Whether its rows already list the nodes each node collects from.</param>
    /// <param name="data">The step's data so far.</param>
    internal GraphStepGraphs(IReadOnlyList<ILayer<T>> layers, Tensor<T> graph, bool isDirected, List<Tensor<T>> data)
    {
        _layers = layers;
        _first = data.Count;
        _directions = isDirected
            ? []
            : layers.OfType<IGraphConvolutionLayer<T>>().Select(DirectionOf).Distinct().ToList();
        if (_directions.Count == 0) data.Add(graph);
        foreach (var direction in _directions) data.Add(GraphNeighborhood<T>.Directed(graph, direction));
    }

    internal static GraphAggregationDirection DirectionOf(IGraphConvolutionLayer<T> layer)
        => layer is IDirectedGraphLayer directed ? directed.AggregationDirection : GraphAggregationDirection.EdgeTargets;

    /// <summary>Gives each graph layer its graph of this step, until the returned scope is disposed.</summary>
    internal GraphStepAdjacency<T>.Scope Install(IReadOnlyList<Tensor<T>> step)
    {
        var graphs = Enumerable.Range(_first, Math.Max(1, _directions.Count)).Select(index => step[index]).ToArray();
        foreach (var layer in _layers.OfType<IGraphConvolutionLayer<T>>())
            layer.SetAdjacencyMatrix(graphs[Math.Max(0, _directions.IndexOf(DirectionOf(layer)))]);
        return GraphStepAdjacency<T>.Enter(graphs);
    }
}
