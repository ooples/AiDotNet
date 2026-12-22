using AiDotNet.Data.Structures;

namespace AiDotNet.Data.Loaders;

/// <summary>
/// Serves graphs that are already in memory.
/// </summary>
/// <remarks>
/// <para>
/// A single graph may carry train, validation and test masks. Several graphs are split graph by graph.
/// </para>
/// <para><b>For Beginners:</b> Put your node features, connections and labels in a <see cref="GraphData{T}"/> and pass it
/// here, then hand this loader to <c>ConfigureDataLoader</c>.</para>
/// </remarks>
/// <typeparam name="T">The numeric type of the graphs.</typeparam>
public class InMemoryGraphDataLoader<T> : GraphDataLoaderBase<T>
{
    private readonly GraphData<T>? _graph;
    private readonly List<GraphData<T>>? _graphs;

    /// <summary>Serves one graph.</summary>
    /// <param name="graph">The graph.</param>
    public InMemoryGraphDataLoader(GraphData<T> graph)
    {
        _graph = graph ?? throw new ArgumentNullException(nameof(graph));
    }

    /// <summary>Serves several graphs, which may differ in size.</summary>
    /// <param name="graphs">The graphs; at least one.</param>
    public InMemoryGraphDataLoader(IReadOnlyList<GraphData<T>> graphs)
    {
        if (graphs is null) throw new ArgumentNullException(nameof(graphs));
        if (graphs.Count == 0 || graphs.Any(graph => graph is null))
            throw new ArgumentException("The list must hold at least one graph and no null entries.", nameof(graphs));
        _graphs = [.. graphs];
    }

    /// <inheritdoc/>
    public override string Name => "InMemoryGraphDataLoader";

    /// <inheritdoc/>
    public override int NumClasses
    {
        get
        {
            var first = _graph ?? _graphs?[0];
            var labels = first?.NodeLabels ?? first?.GraphLabel;
            return labels is null || labels.Rank == 0 ? 0 : labels.Shape[labels.Rank - 1];
        }
    }

    /// <inheritdoc/>
    protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        LoadedGraphData = _graph;
        LoadedGraphs = _graphs;
        GraphLabels = _graphs is null ? null : StackGraphLabels(_graphs);
        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    protected override void UnloadDataCore()
    {
        LoadedGraphData = null;
        LoadedGraphs = null;
        GraphLabels = null;
    }

    // One row per graph; null unless every graph has a label of the same length.
    private static Tensor<T>? StackGraphLabels(List<GraphData<T>> graphs)
    {
        int width = graphs[0].GraphLabel?.Length ?? 0;
        if (width == 0) return null;
        var values = new T[checked(graphs.Count * width)];
        for (int i = 0; i < graphs.Count; i++)
        {
            if (graphs[i].GraphLabel is not { } label || label.Length != width) return null;
            label.ToVector().ToArray().CopyTo(values, i * width);
        }

        return new Tensor<T>([graphs.Count, width], new Vector<T>(values));
    }
}
