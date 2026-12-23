using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The graphs of one training step: one for each way the graph layers prepare it, computed before the step. A dense graph is
/// part of the step's data, so a compiled step reads each step's own. A sparse one is a constant of the compiled step, which
/// therefore serves this graph only (<see cref="Constants"/>).
/// </summary>
/// <typeparam name="T">The numeric type of the graphs.</typeparam>
internal sealed class GraphStepGraphs<T>
{
    private readonly IReadOnlyList<ILayer<T>> _layers;
    private readonly List<object> _preparations = [];
    private readonly List<Tensor<T>> _graphs = [];
    private readonly List<int?> _positions = [];
    private readonly int? _degrees;

    /// <summary>Appends the graphs to the step's data.</summary>
    /// <param name="layers">The network's layers.</param>
    /// <param name="graph">The graph as the caller gave it.</param>
    /// <param name="sample">What a sampler says about the graph, or null for the caller's own graph.</param>
    /// <param name="data">The step's data so far.</param>
    internal GraphStepGraphs(IReadOnlyList<ILayer<T>> layers, Tensor<T> graph, GraphStep<T>? sample, List<Tensor<T>> data)
    {
        _layers = layers;
        graph = GraphEdges<T>.Compact(graph);
        foreach (var layer in layers.OfType<IGraphConvolutionLayer<T>>())
        {
            var preparation = KeyOf(layer);
            if (_preparations.Contains(preparation)) continue;
            _preparations.Add(preparation);
            var prepared = sample?.Source is { } source
                ? source.Cut(GraphNeighborhood<T>.Prepare(layer, GraphEdges<T>.Compact(source.Graph), isDirected: true))
                : GraphNeighborhood<T>.Prepare(layer, graph, sample?.IsDirected == true);
            Add(GraphNeighborhood<T>.ReadsEdges(layer) ? prepared : GraphEdges<T>.Dense(prepared));
        }

        if (_preparations.Count == 0) Add(graph);
        if (sample?.IsDirected == true && Constants.Count > 0) EagerReason = "the step's sampled graph is used once";
        if (sample?.Source is not { } larger) return;
        _degrees = data.Count;
        data.Add(larger.Degrees);

        void Add(Tensor<T> prepared)
        {
            _graphs.Add(prepared);
            _positions.Add(prepared is SparseTensor<T> ? null : data.Count);
            if (prepared is not SparseTensor<T>) data.Add(prepared);
        }
    }

    /// <summary>The graphs that are not part of the step's data.</summary>
    internal IReadOnlyList<object> Constants => _graphs.OfType<SparseTensor<T>>().ToArray();

    /// <summary>Why the step is not compiled, or null: a sampled graph is another one in every step.</summary>
    internal string? EagerReason { get; }

    private static object KeyOf(IGraphConvolutionLayer<T> layer)
        => (GraphNeighborhood<T>.PreparationKey(layer), GraphNeighborhood<T>.ReadsEdges(layer));

    internal static GraphAggregationDirection DirectionOf(IGraphConvolutionLayer<T> layer)
        => layer is IDirectedGraphLayer directed ? directed.AggregationDirection : GraphAggregationDirection.EdgeTargets;

    /// <summary>Gives each graph layer its graph of this step, until the returned scope is disposed.</summary>
    internal GraphStepAdjacency<T>.Scope Install(IReadOnlyList<Tensor<T>> step)
    {
        var graphs = _graphs.Select((graph, index) => _positions[index] is { } position ? step[position] : graph).ToArray();
        foreach (var layer in _layers.OfType<IGraphConvolutionLayer<T>>())
            layer.SetAdjacencyMatrix(graphs[_preparations.IndexOf(KeyOf(layer))]);
        return GraphStepAdjacency<T>.Enter(graphs, _degrees is { } degrees ? step[degrees] : null);
    }
}
