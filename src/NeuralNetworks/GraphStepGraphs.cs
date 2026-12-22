using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The graphs of one training step as step data: one for each way the graph layers prepare it, computed before the step, so
/// that a compiled step reads each step's own.
/// </summary>
/// <typeparam name="T">The numeric type of the graphs.</typeparam>
internal sealed class GraphStepGraphs<T>
{
    private readonly IReadOnlyList<ILayer<T>> _layers;
    private readonly List<object> _preparations = [];
    private readonly int _first;
    private readonly bool _hasDegrees;

    /// <summary>Appends the graphs to the step's data.</summary>
    /// <param name="layers">The network's layers.</param>
    /// <param name="graph">The graph as the caller gave it.</param>
    /// <param name="sample">What a sampler says about the graph, or null for the caller's own graph.</param>
    /// <param name="data">The step's data so far.</param>
    internal GraphStepGraphs(IReadOnlyList<ILayer<T>> layers, Tensor<T> graph, GraphStep<T>? sample, List<Tensor<T>> data)
    {
        _layers = layers;
        _first = data.Count;
        foreach (var layer in layers.OfType<IGraphConvolutionLayer<T>>())
        {
            var preparation = GraphNeighborhood<T>.PreparationKey(layer);
            if (_preparations.Contains(preparation)) continue;
            _preparations.Add(preparation);
            data.Add(sample?.Source is { } source
                ? source.Cut(GraphNeighborhood<T>.Prepare(layer, source.Graph, isDirected: true))
                : GraphNeighborhood<T>.Prepare(layer, graph, sample?.IsDirected == true));
        }

        if (_preparations.Count == 0) data.Add(graph);
        if (sample?.Source is not { } larger) return;
        _hasDegrees = true;
        data.Add(larger.Degrees);
    }

    internal static GraphAggregationDirection DirectionOf(IGraphConvolutionLayer<T> layer)
        => layer is IDirectedGraphLayer directed ? directed.AggregationDirection : GraphAggregationDirection.EdgeTargets;

    /// <summary>Gives each graph layer its graph of this step, until the returned scope is disposed.</summary>
    internal GraphStepAdjacency<T>.Scope Install(IReadOnlyList<Tensor<T>> step)
    {
        var graphs = Enumerable.Range(_first, Math.Max(1, _preparations.Count)).Select(index => step[index]).ToArray();
        foreach (var layer in _layers.OfType<IGraphConvolutionLayer<T>>())
            layer.SetAdjacencyMatrix(graphs[_preparations.IndexOf(GraphNeighborhood<T>.PreparationKey(layer))]);
        return GraphStepAdjacency<T>.Enter(graphs, _hasDegrees ? step[_first + graphs.Length] : null);
    }
}
