using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>A graph layer that changes the caller's graph before it aggregates over it.</summary>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal interface IGraphPreparingLayer<T> : IDirectedGraphLayer
{
    /// <summary>Equal for layers that prepare a graph in the same way.</summary>
    object PreparationKey { get; }

    /// <summary>The graph the layer aggregates over.</summary>
    /// <param name="graph">The graph as the caller gave it.</param>
    /// <param name="isDirected">Whether its rows already list the nodes each node collects from.</param>
    Tensor<T> PrepareGraph(Tensor<T> graph, bool isDirected);
}

/// <summary>What a graph convolution does to a graph: direction, then self-loops, scaling and diagonal enhancement.</summary>
internal readonly record struct GraphPreparation(
    GraphAggregationDirection Direction, bool AddSelfLoops, GraphNormalization Normalization, double DiagonalEnhancement,
    bool ConnectionsOnly = false)
{
    /// <summary>Whether the graph is used exactly as it was given, apart from its direction.</summary>
    internal bool KeepsWeights => !AddSelfLoops && !ConnectionsOnly && Normalization == GraphNormalization.None && DiagonalEnhancement == 0.0;
}

/// <summary>
/// Prepares graphs for one layer and keeps the last result until the graph is replaced or changed in place.
/// </summary>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
internal sealed class GraphPreparationCache<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    private Tensor<T>? _source;
    private object? _storage;
    private int _version;
    private bool _isDirected;
    private IGraphNormalization<T>? _custom;
    private Tensor<T>? _prepared;

    internal Tensor<T> Prepare(Tensor<T> graph, bool isDirected, GraphPreparation preparation, IGraphNormalization<T>? custom)
    {
        if (preparation.KeepsWeights && (isDirected || preparation.Direction == GraphAggregationDirection.EdgeTargets))
            return graph;

        // A training plan replays without running this method, so its trace has to record the operations.
        if (GraphMode.IsActive && !GraphMode.IsInferenceTrace)
            return Compute(graph, isDirected, preparation, custom);

        if (_prepared is not null && ReferenceEquals(graph, _source) && ReferenceEquals(graph.StorageIdentity, _storage)
            && graph.StorageMutationVersion == _version && isDirected == _isDirected && ReferenceEquals(custom, _custom))
        {
            return _prepared;
        }

        // An inference plan keeps the result as a constant; the network drops its plans when the graph changes.
        using (GraphMode.SuspendRecording())
        using (new NoGradScope<T>())
        {
            var prepared = Compute(graph, isDirected, preparation, custom);
            _prepared = prepared is SparseTensor<T> ? prepared : prepared.Contiguous();
        }

        _source = graph;
        _storage = graph.StorageIdentity;
        _version = graph.StorageMutationVersion;
        _isDirected = isDirected;
        _custom = custom;
        return _prepared;
    }

    private static Tensor<T> Compute(Tensor<T> graph, bool isDirected, GraphPreparation preparation, IGraphNormalization<T>? custom)
    {
        if (graph is SparseTensor<T>)
            return Compute(GraphEdges<T>.Of(graph), isDirected, preparation, custom).ToTensor();

        var result = isDirected ? graph : GraphNeighborhood<T>.Directed(graph, preparation.Direction);
        // Attention reads only which entries are not zero. Weights of 1 keep a self-loop from cancelling a weight of -1.
        if (preparation.ConnectionsOnly)
            result = Engine.TensorSubtract(Ones(result), Engine.TensorEquals(result, NumOps.Zero));
        if (preparation.AddSelfLoops)
            result = Engine.TensorAdd(result, Identity(graph));
        result = preparation.Normalization switch
        {
            GraphNormalization.None => result,
            GraphNormalization.Symmetric => Symmetric(result),
            GraphNormalization.Row => Engine.TensorMultiply(result, Tiled(Reciprocal(Degrees(result)), result, 1)),
            GraphNormalization.Custom => Custom(result, custom),
            _ => throw new ArgumentOutOfRangeException(nameof(preparation), preparation.Normalization, "Unknown graph normalization."),
        };
        if (preparation.DiagonalEnhancement != 0.0)
        {
            result = Engine.TensorAdd(result, Engine.TensorMultiplyScalar(
                Engine.TensorMultiply(result, Identity(graph)), NumOps.FromDouble(preparation.DiagonalEnhancement)));
        }

        return result;
    }

    // The same steps on the connections of a sparse graph.
    private static GraphEdges<T> Compute(GraphEdges<T> graph, bool isDirected, GraphPreparation preparation, IGraphNormalization<T>? custom)
    {
        var result = isDirected ? graph : graph.Directed(preparation.Direction);
        if (preparation.ConnectionsOnly) result = result.Reweighted((_, _, _) => 1.0);
        if (preparation.AddSelfLoops) result = result.WithSelfLoops(1.0);
        switch (preparation.Normalization)
        {
            case GraphNormalization.None:
                break;
            case GraphNormalization.Symmetric:
                var sums = result.WeightSums();
                if (sums.Any(sum => sum < 0.0)) throw NegativeSum(nameof(graph));
                result = result.Reweighted((row, column, weight) => sums[row] == 0.0 || sums[column] == 0.0
                    ? 0.0
                    : weight / Math.Sqrt(sums[row]) / Math.Sqrt(sums[column]));
                break;
            case GraphNormalization.Row:
                var rowSums = result.WeightSums();
                result = result.Reweighted((row, _, weight) => rowSums[row] == 0.0 ? 0.0 : weight / rowSums[row]);
                break;
            case GraphNormalization.Custom:
                result = GraphEdges<T>.Of(Custom(GraphEdges<T>.Dense(result.ToTensor()), custom));
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(preparation), preparation.Normalization, "Unknown graph normalization.");
        }

        return preparation.DiagonalEnhancement == 0.0
            ? result
            : result.Reweighted((row, column, weight) => row == column ? weight * (1.0 + preparation.DiagonalEnhancement) : weight);
    }

    private static ArgumentException NegativeSum(string parameterName) => new(
        "Symmetric normalization takes the square root of each node's summed connection weights, but a sum is negative. "
        + "Use another normalization for this graph.", parameterName);

    private static Tensor<T> Symmetric(Tensor<T> graph)
    {
        var degrees = Degrees(graph);
        if (!GraphMode.IsActive
            && !EqualityComparer<T>.Default.Equals(Engine.TensorSum(Engine.TensorLessThan(degrees, NumOps.Zero)), NumOps.Zero))
        {
            throw NegativeSum(nameof(graph));
        }

        var isolated = Engine.TensorEquals(degrees, NumOps.Zero);
        var scale = Engine.TensorSubtract(
            Engine.TensorDivide(Ones(degrees), Engine.TensorSqrt(Engine.TensorAdd(degrees, isolated))), isolated);
        int rank = graph.Rank;
        var columns = Engine.TensorPermute(scale, rank == 3 ? new[] { 0, 2, 1 } : new[] { 1, 0 }).Contiguous();
        return Engine.TensorMultiply(Engine.TensorMultiply(graph, Tiled(scale, graph, 1)), Tiled(columns, graph, 2));
    }

    // [.., nodes, 1]
    private static Tensor<T> Degrees(Tensor<T> graph) => Engine.ReduceSum(graph, [graph.Rank - 1], keepDims: true);

    // 1 / degree, and 0 for a node without connections.
    private static Tensor<T> Reciprocal(Tensor<T> degrees)
    {
        var isolated = Engine.TensorEquals(degrees, NumOps.Zero);
        return Engine.TensorSubtract(Engine.TensorDivide(Ones(degrees), Engine.TensorAdd(degrees, isolated)), isolated);
    }

    private static Tensor<T> Ones(Tensor<T> like)
    {
        var ones = new Tensor<T>(like._shape);
        ones.Fill(NumOps.One);
        return ones;
    }

    // Repeats a column ([.., nodes, 1], axis 1 from the end) or a row ([.., 1, nodes], axis 2 from the end) over the graph.
    private static Tensor<T> Tiled(Tensor<T> values, Tensor<T> graph, int axisFromEnd)
    {
        var repeats = Enumerable.Repeat(1, graph.Rank).ToArray();
        repeats[graph.Rank - axisFromEnd] = graph.Shape[graph.Rank - 1];
        return Engine.TensorTile(values, repeats);
    }

    private static Tensor<T> Identity(Tensor<T> graph)
    {
        int nodes = graph.Shape[graph.Rank - 1];
        var identity = Engine.TensorEye<T>(nodes);
        return graph.Rank == 2
            ? identity
            : Engine.TensorTile(Engine.Reshape(identity, [1, nodes, nodes]), [graph.Shape[0], 1, 1]);
    }

    private static Tensor<T> Custom(Tensor<T> graph, IGraphNormalization<T>? custom)
    {
        if (custom is null)
            throw new InvalidOperationException("The graph normalization is Custom, but no normalization object is set.");
        if (graph.Rank == 2) return Checked(custom.Normalize(graph), graph);
        var graphs = Enumerable.Range(0, graph.Shape[0])
            .Select(index => graph.Slice(index).Contiguous())
            .Select(single => Engine.Reshape(Checked(custom.Normalize(single), single), [1, single.Shape[0], single.Shape[1]]))
            .ToArray();
        return Engine.TensorConcatenate(graphs, 0);
    }

    private static Tensor<T> Checked(Tensor<T> result, Tensor<T> graph)
        => result is not null && result._shape.SequenceEqual(graph._shape)
            ? result
            : throw new InvalidOperationException(
                $"The custom graph normalization must return a [{string.Join(", ", graph.Shape.ToArray())}] matrix; it returned "
                + (result is null ? "null." : $"[{string.Join(", ", result.Shape.ToArray())}]."));
}
