using AiDotNet.Data;
using AiDotNet.Data.Graph;
using AiDotNet.Data.Structures;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The graphs of one build: their split into training, validation and test nodes, and the batches of each epoch.
/// </summary>
/// <remarks>
/// One graph is split by its masks, or at random when it has none. Several graphs are split graph by graph, and the
/// graphs of a batch are joined into one graph without connections between them. A model that predicts whole graphs learns
/// from one label per graph.
/// </remarks>
/// <typeparam name="T">The numeric type of the graphs.</typeparam>
internal sealed class GraphTrainingSet<T>
{
    private const double HeldOutShare = 0.15;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly List<Part> _graphs;
    private readonly GraphTrainingOptions _options;
    private readonly Func<Tensor<T>, Tensor<T>> _graphForSampling;

    // The order of the batches and the sampled neighbours of the current epoch. Each epoch draws from its own numbers, so
    // that a search can repeat a run and a run can continue at any epoch.
    private Random _random;

    // Node rows when there is one graph, graph numbers when there are several.
    private readonly int[] _train;
    private readonly int[] _validation;
    private readonly int[] _test;

    private readonly bool _hideTestNodesInValidation;

    // What training sees of a single graph: its features, connections and labels, and the rows whose labels count.
    private readonly Part? _trainingGraph;

    private Part? _withoutTestNodes;
    private Part? _samplingGraph;
    private int[] _samplingNodes = [];
    private GraphNeighborSampler<T>? _sampler;

    internal GraphTrainingSet(
        IReadOnlyList<GraphData<T>> graphs, GraphTrainingOptions options, int? modelSeed, bool hideHeldOutNodes,
        bool wholeGraphs, Tensor<T>? graphLabels, Func<Tensor<T>, Tensor<T>> graphForSampling)
    {
        if (graphs.Count == 0) throw new InvalidOperationException("The graph data loader holds no graphs.");
        if (wholeGraphs && options.NodeBatchSize is not null)
        {
            throw new NotSupportedException(
                $"{nameof(GraphTrainingOptions.NodeBatchSize)} trains on some of the nodes, but this model predicts whole graphs.");
        }

        if (wholeGraphs && graphs.Count == 1)
        {
            throw new InvalidOperationException(
                "This model predicts whole graphs, so it learns from several, but the loader holds one. Give the loader a list of "
                + "graphs, or make the model predict nodes.");
        }

        // Asked for by the caller, not taken from the paper: then the test nodes do not take part in validation either.
        _hideTestNodesInValidation = options.HideHeldOutNodes == true;
        _options = options;
        _graphForSampling = graphForSampling;
        Seed = options.Seed ?? modelSeed ?? RandomHelper.CreateSecureRandom().Next();
        _random = RandomHelper.CreateSeededRandom(Seed);
        _graphs = graphs.Select((graph, index) => Read(graph, index, graphs.Count, wholeGraphs, graphLabels)).ToList();
        foreach (var graph in _graphs)
        {
            if (graph.Features.Shape[1] != _graphs[0].Features.Shape[1] || graph.Labels.Shape[1] != _graphs[0].Labels.Shape[1])
                throw new InvalidOperationException("All graphs must have the same number of node features and of label columns.");
        }

        if (HasSeveralGraphs)
        {
            if (graphs.Any(graph => graph.TrainMask is not null || graph.ValMask is not null || graph.TestMask is not null))
            {
                throw new NotSupportedException(
                    "Several graphs are split graph by graph, so their node masks would be ignored. Remove the masks, or join the graphs into one.");
            }

            (_train, _validation, _test) = Split(_graphs.Count);
        }
        else
        {
            (_train, _validation, _test) = SplitNodes(graphs[0], _graphs[0].Features.Shape[0]);
            _trainingGraph = hideHeldOutNodes
                ? WithoutNodes(_graphs[0], _validation.Concat(_test))
                : new Part(_graphs[0].Features, _graphs[0].Graph, _graphs[0].Labels, _train, _graphs[0].Sizes);
        }
    }

    /// <summary>The seed of the split, the order and the sampling: the caller's, the model's or a random one.</summary>
    internal int Seed { get; }

    internal bool HasSeveralGraphs => _graphs.Count > 1;

    /// <summary>Whether a step takes a batch of whole graphs.</summary>
    internal bool BatchesGraphs => HasSeveralGraphs && _options.NodeBatchSize is null;

    /// <summary>The nodes of one graph, or the graphs of several, in each split.</summary>
    internal (int Training, int Validation, int Test) SplitSizes => (_train.Length, _validation.Length, _test.Length);

    internal int FeatureCount => _graphs[0].Features.Shape[1];

    internal int OutputCount => _graphs[0].Labels.Shape[1];

    /// <summary>The only graph, or null when there are several.</summary>
    internal Tensor<T>? SingleGraph => HasSeveralGraphs ? null : _graphs[0].Graph;

    internal bool HasValidation => _validation.Length > 0;

    internal bool HasTest => _test.Length > 0;

    internal long StepsPerEpoch(int graphBatchSize)
    {
        long items = _options.NodeBatchSize is not null
            ? HasSeveralGraphs ? _train.Sum(index => (long)_graphs[index].Features.Shape[0]) : _train.Length
            : HasSeveralGraphs ? _train.Length : 1;
        int size = _options.NodeBatchSize ?? (HasSeveralGraphs ? graphBatchSize : 1);
        return (items + size - 1) / size;
    }

    /// <summary>The batches of one epoch.</summary>
    /// <param name="epoch">The epoch, counted from 0. The same epoch always gives the same batches.</param>
    /// <param name="graphBatchSize">Graphs per step when there are several and no node batches.</param>
    /// <param name="neighborsPerHop">The sampled neighbours per hop, the hop next to the batch's nodes first.</param>
    internal IEnumerable<Part> Batches(int epoch, int graphBatchSize, int[] neighborsPerHop)
    {
        _random = RandomHelper.CreateSeededRandom(unchecked((Seed * 31) + ((epoch + 1) * (int)0x9E3779B1u)));
        if (_options.NodeBatchSize is int nodeBatch)
        {
            if (_samplingGraph is null)
            {
                _samplingGraph = _trainingGraph ?? Join(_train);
                _samplingNodes = _samplingGraph.LabelledRows ?? Enumerable.Range(0, _samplingGraph.Features.Shape[0]).ToArray();
                _sampler = new GraphNeighborSampler<T>(_graphForSampling(_samplingGraph.Graph));
            }

            var source = _samplingGraph;
            var sampler = _sampler ?? throw new InvalidOperationException("The neighbour sampler was not created.");
            foreach (var targets in Chunks(_samplingNodes, nodeBatch))
            {
                var (nodes, graph) = sampler.Sample(targets, neighborsPerHop, _random);
                // The batch's own nodes come first. A sampled neighbour is only aggregated: its label is not used.
                yield return new Part(
                    BatchGather.Rows(source.Features, nodes), graph, BatchGather.Rows(source.Labels, nodes),
                    Enumerable.Range(0, targets.Length).ToArray(), [nodes.Length], isSampled: true);
            }
        }
        else if (_trainingGraph is not null)
        {
            yield return _trainingGraph;
        }
        else
        {
            foreach (var batch in Chunks(_train, graphBatchSize))
                yield return Join(batch);
        }
    }

    /// <summary>Features, labels and predictions of the nodes of one split, predicted on whole graphs.</summary>
    /// <param name="split">Which nodes.</param>
    /// <param name="predict">Predicts all nodes of a graph from its features and connections.</param>
    internal (Tensor<T> Features, Tensor<T> Labels, Tensor<T> Predictions) Evaluate(
        GraphSplit split, Func<Tensor<T>, Tensor<T>, Tensor<T>> predict)
    {
        var chosen = split switch
        {
            GraphSplit.Training => _train,
            GraphSplit.Validation => _validation,
            _ => _test,
        };
        if (!HasSeveralGraphs)
        {
            var graph = _graphs[0];
            if (split == GraphSplit.Validation && _hideTestNodesInValidation && _test.Length > 0)
            {
                // The validation nodes keep their order, so their rows only move up past the hidden ones.
                var hidden = new HashSet<int>(_test);
                chosen = _validation.OrderBy(node => node).Select(node => node - _test.Count(other => other < node)).ToArray();
                graph = _withoutTestNodes ??= WithoutNodes(graph, hidden);
            }

            var predictions = predict(graph.Features, graph.Graph);
            return (BatchGather.Rows(graph.Features, chosen), BatchGather.Rows(graph.Labels, chosen), BatchGather.Rows(predictions, chosen));
        }

        return (
            Stack(chosen.Select(index => _graphs[index].Features).ToList()),
            Stack(chosen.Select(index => _graphs[index].Labels).ToList()),
            Stack(chosen.Select(index => predict(_graphs[index].Features, _graphs[index].Graph)).ToList()));
    }

    // The graph of the remaining nodes. A hidden node leaves no feature, label or connection behind.
    private Part WithoutNodes(Part full, IEnumerable<int> hiddenNodes)
    {
        int nodes = full.Features.Shape[0];
        var hidden = new HashSet<int>(hiddenNodes);
        var kept = Enumerable.Range(0, nodes).Where(node => !hidden.Contains(node)).ToArray();
        var adjacency = full.Graph.ToVector().ToArray();
        var values = new T[checked(kept.Length * kept.Length)];
        for (int row = 0; row < kept.Length; row++)
        {
            for (int column = 0; column < kept.Length; column++)
                values[(row * kept.Length) + column] = adjacency[(kept[row] * nodes) + kept[column]];
        }

        var labelled = new HashSet<int>(_train);
        return new Part(
            BatchGather.Rows(full.Features, kept),
            new Tensor<T>([kept.Length, kept.Length], new Vector<T>(values)),
            BatchGather.Rows(full.Labels, kept),
            Enumerable.Range(0, kept.Length).Where(row => labelled.Contains(kept[row])).ToArray(), [kept.Length]);
    }

    private IEnumerable<int[]> Chunks(int[] items, int size)
    {
        var order = (int[])items.Clone();
        if (_options.Shuffle != false) Shuffle(order);
        for (int start = 0; start < order.Length; start += size)
            yield return order.Skip(start).Take(size).ToArray();
    }

    private void Shuffle(int[] items)
    {
        for (int i = items.Length - 1; i > 0; i--)
        {
            int swap = _random.Next(i + 1);
            (items[i], items[swap]) = (items[swap], items[i]);
        }
    }

    private (int[] Train, int[] Validation, int[] Test) Split(int count)
    {
        var order = Enumerable.Range(0, count).ToArray();
        Shuffle(order);
        int heldOut = count < 3 ? 0 : Math.Max(1, (int)Math.Round(count * HeldOutShare));
        return (order.Skip(2 * heldOut).ToArray(), order.Take(heldOut).ToArray(), order.Skip(heldOut).Take(heldOut).ToArray());
    }

    private (int[] Train, int[] Validation, int[] Test) SplitNodes(GraphData<T> graph, int nodes)
    {
        if (graph.TrainMask is null && graph.ValMask is null && graph.TestMask is null) return Split(nodes);
        if (graph.TrainMask is null || graph.ValMask is null || graph.TestMask is null)
        {
            throw new InvalidOperationException(
                "The graph has some of TrainMask, ValMask and TestMask but not all. Set all three (a mask may select no nodes), "
                + "or none to split the nodes 70/15/15 at random.");
        }

        var train = Selected(graph.TrainMask, nodes, nameof(graph.TrainMask));
        var validation = Selected(graph.ValMask, nodes, nameof(graph.ValMask));
        var test = Selected(graph.TestMask, nodes, nameof(graph.TestMask));
        if (train.Length == 0) throw new InvalidOperationException("TrainMask selects no nodes, so there is nothing to learn from.");
        if (train.Intersect(validation).Any() || train.Intersect(test).Any() || validation.Intersect(test).Any())
            throw new InvalidOperationException("TrainMask, ValMask and TestMask must not select the same node.");
        return (train, validation, test);
    }

    private static int[] Selected(Tensor<T> mask, int nodes, string name)
    {
        if (mask.Length != nodes)
            throw new InvalidOperationException($"{name} has {mask.Length} entries but the graph has {nodes} nodes.");
        var values = mask.ToVector().ToArray();
        T zero = NumOps.Zero;
        return Enumerable.Range(0, nodes).Where(node => !EqualityComparer<T>.Default.Equals(values[node], zero)).ToArray();
    }

    private static Part Read(GraphData<T> graph, int index, int count, bool wholeGraphs, Tensor<T>? graphLabels)
    {
        string name = count == 1 ? "The graph" : $"Graph {index}";
        var features = graph.NodeFeatures;
        if (features.Rank != 2 || features.Shape[0] == 0)
            throw new InvalidOperationException($"{name} needs node features of shape [nodes, features].");
        int nodes = features.Shape[0];
        var labels = wholeGraphs ? GraphLabel(graph, index, count, graphLabels, name) : NodeLabels(graph, nodes, name);
        var adjacency = graph.AdjacencyMatrix ?? FromEdges(graph.EdgeIndex, nodes, name);
        if (adjacency.Rank == 3 && adjacency.Shape[0] == 1)
            adjacency = adjacency.Reshape([adjacency.Shape[1], adjacency.Shape[2]]);
        if (adjacency.Rank != 2 || adjacency.Shape[0] != nodes || adjacency.Shape[1] != nodes)
        {
            throw new InvalidOperationException(
                $"{name} needs an adjacency matrix of shape [{nodes}, {nodes}]; got [{string.Join(", ", adjacency.Shape.ToArray())}].");
        }

        return new Part(features, adjacency, labels, null, [nodes]);
    }

    private static Tensor<T> NodeLabels(GraphData<T> graph, int nodes, string name)
    {
        if (graph.NodeLabels is not { } labels)
            throw new InvalidOperationException($"{name} has no node labels, which this model learns from.");
        if (labels.Rank != 2 || labels.Shape[0] != nodes)
        {
            throw new InvalidOperationException(
                $"{name} needs node labels of shape [{nodes}, outputs], one row per node (one-hot for classes); "
                + $"got [{string.Join(", ", labels.Shape.ToArray())}].");
        }

        return labels;
    }

    // The graph's own label, or its row in the loader's labels.
    private static Tensor<T> GraphLabel(GraphData<T> graph, int index, int count, Tensor<T>? graphLabels, string name)
    {
        if (graph.GraphLabel is { } own) return own.Reshape([1, own.Length]);
        if (graphLabels is null)
            throw new InvalidOperationException($"{name} has no graph label, which this model learns from. Set GraphLabel (one-hot for classes).");
        if (graphLabels.Rank != 2 || graphLabels.Shape[0] != count)
        {
            throw new InvalidOperationException(
                $"The loader needs graph labels of shape [{count}, outputs], one row per graph; "
                + $"got [{string.Join(", ", graphLabels.Shape.ToArray())}].");
        }

        return BatchGather.Rows(graphLabels, [index]);
    }

    // Row = source, column = target, as the citation loader fills its matrix.
    private static Tensor<T> FromEdges(Tensor<T> edges, int nodes, string name)
    {
        if (edges.Length == 0) return new Tensor<T>([nodes, nodes]);
        if (edges.Rank != 2 || (edges.Shape[0] != 2 && edges.Shape[1] != 2))
            throw new InvalidOperationException($"{name} needs an edge index of shape [edges, 2] or [2, edges].");
        if (edges.Shape[0] == 2 && edges.Shape[1] == 2)
        {
            throw new InvalidOperationException(
                $"{name} has an edge index of shape [2, 2], which can be read by row or by column. Set AdjacencyMatrix instead.");
        }

        var values = GraphTensorHelper.EdgeIndexToInt32(edges);
        var adjacency = new T[checked(nodes * nodes)];
        T zero = NumOps.Zero;
        for (int i = 0; i < adjacency.Length; i++) adjacency[i] = zero;
        T one = NumOps.One;
        bool byRow = edges.Shape[1] == 2;
        int count = byRow ? edges.Shape[0] : edges.Shape[1];
        for (int edge = 0; edge < count; edge++)
        {
            int source = byRow ? values[2 * edge] : values[edge];
            int target = byRow ? values[(2 * edge) + 1] : values[count + edge];
            if (source < 0 || source >= nodes || target < 0 || target >= nodes)
                throw new InvalidOperationException($"{name} has an edge from {source} to {target} but only {nodes} nodes.");
            adjacency[(source * nodes) + target] = one;
        }

        return new Tensor<T>([nodes, nodes], new Vector<T>(adjacency));
    }

    // One graph whose blocks are the given graphs, with no connection between them.
    private Part Join(int[] graphs)
    {
        if (graphs.Length == 1) return _graphs[graphs[0]];
        var parts = graphs.Select(index => _graphs[index]).ToList();
        return new Part(
            Stack(parts.Select(part => part.Features).ToList()),
            GraphModelGraph<T>.JoinBlocks(parts.Select(part => part.Graph).ToList()),
            Stack(parts.Select(part => part.Labels).ToList()),
            null,
            parts.Select(part => part.Features.Shape[0]).ToArray());
    }

    private static Tensor<T> Stack(List<Tensor<T>> tensors)
    {
        if (tensors.Count == 1) return tensors[0];
        int width = tensors[0].Shape[1];
        var values = new T[tensors.Sum(tensor => tensor.Length)];
        int start = 0;
        foreach (var tensor in tensors)
        {
            tensor.ToVector().ToArray().CopyTo(values, start);
            start += tensor.Length;
        }

        return new Tensor<T>([values.Length / width, width], new Vector<T>(values));
    }

    /// <summary>One graph with its labels, as a step or a prediction takes it.</summary>
    internal sealed class Part(Tensor<T> features, Tensor<T> graph, Tensor<T> labels, int[]? labelledRows, int[] sizes, bool isSampled = false)
    {
        internal Tensor<T> Features { get; } = features;
        internal Tensor<T> Graph { get; } = graph;
        internal Tensor<T> Labels { get; } = labels;

        /// <summary>The nodes whose labels count, or null for all of them.</summary>
        internal int[]? LabelledRows { get; } = labelledRows;

        /// <summary>The number of nodes of each graph joined into this one.</summary>
        internal int[] Sizes { get; } = sizes;

        /// <summary>Whether the graph was drawn by the neighbour sampler, whose rows list the nodes each node collects from.</summary>
        internal bool IsSampled { get; } = isSampled;
    }
}

/// <summary>Which nodes of a <see cref="GraphTrainingSet{T}"/> are meant.</summary>
internal enum GraphSplit
{
    Training,
    Validation,
    Test,
}
