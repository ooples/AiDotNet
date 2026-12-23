using AiDotNet.Data;
using AiDotNet.Data.Graph;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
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
    private const int DefaultClusterCount = 50;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly List<GraphStep<T>> _graphs;
    private readonly GraphTrainingOptions _options;
    private readonly IReadOnlyList<ILayer<T>> _layers;

    // The order of the batches and the sampled neighbours of the current epoch. Each epoch draws from its own numbers, so
    // that a search can repeat a run and a run can continue at any epoch.
    private Random _random;

    // Node rows when there is one graph, graph numbers when there are several.
    private readonly int[] _train;
    private readonly int[] _validation;
    private readonly int[] _test;
    private readonly int[] _unused;

    private readonly GraphDataPreparation<T>? _preparation;
    private Action? _fitPreparation;

    private readonly bool _hideTestNodesInValidation;

    // What training sees of a single graph: its features, connections and labels, and the rows whose labels count.
    private readonly GraphStep<T>? _trainingGraph;

    private GraphStep<T>? _withoutTestNodes;
    // The rows of the caller's graph that training sees, or null for all of them.
    private readonly int[]? _trainingGraphNodes;

    private Sampling? _sampling;

    internal GraphTrainingSet(
        IReadOnlyList<GraphData<T>> graphs, GraphTrainingOptions options, int? modelSeed, bool hideHeldOutNodes,
        bool wholeGraphs, Tensor<T>? graphLabels, IReadOnlyList<ILayer<T>> layers, GraphDataPreparation<T>? preparation = null,
        GraphSplitRows? split = null)
    {
        if (graphs.Count == 0) throw new InvalidOperationException("The graph data loader holds no graphs.");
        if (wholeGraphs && options.SamplerInUse != GraphSamplerType.WholeGraph)
        {
            throw new NotSupportedException(
                $"{(options.Sampler is null ? nameof(options.NodeBatchSize) : $"{nameof(options.Sampler)} = {options.Sampler}")} trains "
                + "on some of the nodes, but this model predicts whole graphs.");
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
        _layers = layers;
        Seed = options.Seed ?? modelSeed ?? RandomHelper.CreateSecureRandom().Next();
        _random = RandomHelper.CreateSeededRandom(Seed);
        _graphs = graphs.Select((graph, index) => Read(graph, index, graphs.Count, wholeGraphs, graphLabels)).ToList();
        foreach (var graph in _graphs)
        {
            if (graph.Features.Shape[1] != _graphs[0].Features.Shape[1] || graph.Labels.Shape[1] != _graphs[0].Labels.Shape[1])
                throw new InvalidOperationException("All graphs must have the same number of node features and of label columns.");
        }

        _preparation = preparation;
        if (HasSeveralGraphs)
        {
            if (graphs.Any(graph => graph.TrainMask is not null || graph.ValMask is not null || graph.TestMask is not null))
            {
                throw new NotSupportedException(
                    "Several graphs are split graph by graph, so their node masks would be ignored. Remove the masks, or join the graphs into one.");
            }

            split ??= preparation is { HasSplitter: true }
                ? preparation.Split(null, wholeGraphs ? Stack(_graphs.Select(graph => graph.Labels).ToList()) : null, _graphs.Count)
                : Split(_graphs.Count);
        }
        else
        {
            split ??= SplitNodes(graphs[0], _graphs[0].Features.Shape[0]);
        }

        (_train, _validation, _test, _unused) = split;
        if (preparation is not null) Prepare(preparation);
        if (!HasSeveralGraphs)
        {
            if (hideHeldOutNodes)
            {
                _trainingGraphNodes = Without(_graphs[0], _validation.Concat(_test).Concat(_unused));
                _trainingGraph = PartOf(_graphs[0], _trainingGraphNodes);
            }
            else
            {
                _trainingGraph = new GraphStep<T>(_graphs[0].Features, _graphs[0].Graph, _graphs[0].Labels, _train, _graphs[0].Sizes);
            }
        }

        if (options.ClusterAssignments is not { } assignments) return;
        if (HasSeveralGraphs)
            throw new NotSupportedException($"{nameof(options.ClusterAssignments)} is for one graph, but the loader holds several.");
        if (assignments.Count != _graphs[0].Features.Shape[0])
        {
            throw new ArgumentException(
                $"{nameof(options.ClusterAssignments)} has {assignments.Count} entries, but the graph has {_graphs[0].Features.Shape[0]} nodes.",
                nameof(options));
        }
    }

    // Fitted on the training nodes or graphs only, and applied to all of them.
    private void Prepare(GraphDataPreparation<T> preparation)
    {
        Tensor<T> TrainingRows(Func<GraphStep<T>, Tensor<T>> rows)
            => HasSeveralGraphs ? Stack(_train.Select(index => rows(_graphs[index])).ToList()) : BatchGather.Rows(rows(_graphs[0]), _train);
        var features = TrainingRows(graph => graph.Features);
        var labels = TrainingRows(graph => graph.Labels);
        _fitPreparation = () => preparation.Fit(features, labels);
        _fitPreparation();
        for (int i = 0; i < _graphs.Count; i++)
        {
            var graph = _graphs[i];
            _graphs[i] = new GraphStep<T>(
                preparation.Features(graph.Features), graph.Graph, preparation.Labels(graph.Labels), graph.LabelledRows, graph.Sizes);
        }
    }

    /// <summary>Fits the transformations on this set's training part once more, after a fold fitted them on its own.</summary>
    internal void FitPreparationAgain() => _fitPreparation?.Invoke();

    /// <summary>
    /// The nodes or graphs that folds are made of: the ones for training and validation. The test ones stay out.
    /// </summary>
    internal int[] RowsForFolds => [.. _train.Concat(_validation).OrderBy(row => row)];

    /// <summary>The split of a fold: a seeded sixth of its training rows stops the training, and its held-out rows are scored.</summary>
    internal GraphSplitRows ForFold(int[] training, int[] heldOut, int fold)
    {
        var order = (int[])training.Clone();
        GraphSampling.Shuffle(order, RandomHelper.CreateSeededRandom(unchecked((Seed * 31) + fold)));
        int stopping = order.Length < 2 ? 0 : Math.Max(1, order.Length / 6);
        var used = new HashSet<int>(RowsForFolds);
        return new GraphSplitRows([.. order.Skip(stopping).OrderBy(row => row)], [.. order.Take(stopping).OrderBy(row => row)], heldOut,
            [.. _test.Concat(used.Except(training).Except(heldOut)).Concat(_unused).Distinct()]).Checked(int.MaxValue, "The cross-validator");
    }

    /// <summary>Features and labels of the given rows for a validator to choose folds from. It never trains on them.</summary>
    internal (Tensor<T> Features, Tensor<T> Labels) ForChoosingFolds(int[] rows, bool wholeGraphs)
    {
        if (!HasSeveralGraphs)
            return (BatchGather.Rows(_graphs[0].Features, rows), AsColumn(BatchGather.Rows(_graphs[0].Labels, rows)));
        var numbers = GraphDataPreparation<T>.RowNumbers(rows.Length);
        return (numbers, wholeGraphs ? AsColumn(Stack(rows.Select(row => _graphs[row].Labels).ToList())) : numbers);
    }

    private static Tensor<T> AsColumn(Tensor<T> labels)
        => new([labels.Shape[0], 1], GraphDataPreparation<T>.ClassNumbers(labels));

    /// <summary>One graph that training sees, for settings that measure the trained model on sample data.</summary>
    internal (Tensor<T> Features, Tensor<T> Graph) SampleInput
        => _trainingGraph is { } graph ? (graph.Features, graph.Graph) : (_graphs[_train[0]].Features, _graphs[_train[0]].Graph);

    /// <summary>Puts scaled labels or predictions back into their own units, where the scaling can be undone.</summary>
    internal Tensor<T> InOwnUnits(Tensor<T> rows) => _preparation?.InOwnUnits(rows) ?? rows;

    /// <summary>Describes the graphs and their split, so that a later build can tell whether it has the same ones.</summary>
    internal void Describe(AiDotNet.HyperparameterOptimization.SettingsDescription<T> settings)
    {
        settings.Add("graphs", _graphs.Count);
        for (int i = 0; i < _graphs.Count; i++)
        {
            settings.Add($"graph {i} features", _graphs[i].Features);
            settings.Add($"graph {i} connections", GraphEdges<T>.Stored(_graphs[i].Graph));
            settings.Add($"graph {i} labels", _graphs[i].Labels);
        }

        settings.Add("training rows", string.Join(",", _train));
        settings.Add("validation rows", string.Join(",", _validation));
        settings.Add("test rows", string.Join(",", _test));
    }

    /// <summary>The seed of the split, the order and the sampling: the caller's, the model's or a random one.</summary>
    internal int Seed { get; }

    internal bool HasSeveralGraphs => _graphs.Count > 1;

    /// <summary>Whether a step takes a batch of whole graphs.</summary>
    internal bool BatchesGraphs => HasSeveralGraphs && _options.SamplerInUse == GraphSamplerType.WholeGraph;

    /// <summary>The nodes of one graph, or the graphs of several, in each split.</summary>
    internal (int Training, int Validation, int Test) SplitSizes => (_train.Length, _validation.Length, _test.Length);

    internal int FeatureCount => _graphs[0].Features.Shape[1];

    internal int OutputCount => _graphs[0].Labels.Shape[1];

    /// <summary>The only graph, or null when there are several.</summary>
    internal Tensor<T>? SingleGraph => HasSeveralGraphs ? null : _graphs[0].Graph;

    internal bool HasValidation => _validation.Length > 0;

    internal bool HasTest => _test.Length > 0;

    /// <summary>The steps of an epoch, or 1 for a sampler of the user, who decides it.</summary>
    internal long StepsPerEpoch(int graphBatchSize) => _options.SamplerInUse switch
    {
        GraphSamplerType.WholeGraph => HasSeveralGraphs ? Batches(_train.Length, graphBatchSize) : 1,
        GraphSamplerType.Neighbors or GraphSamplerType.NeighborsWithRepeats => Batches(ForSampling().Nodes.Length, _options.NodeBatchSize ?? 1),
        GraphSamplerType.Clusters => Batches(ForSampling().Clusters.Length, _options.ClustersPerBatch ?? 1),
        GraphSamplerType.RandomSubgraph => GraphSubgraphSampler<T>.StepsPerEpoch(_options, ForSampling().Nodes.Length),
        _ => 1,
    };

    private static long Batches(long items, int size) => (items + size - 1) / size;

    /// <summary>The batches of one epoch.</summary>
    /// <param name="epoch">The epoch, counted from 0. The same epoch always gives the same batches.</param>
    /// <param name="graphBatchSize">Graphs per step when there are several and no sampler.</param>
    /// <param name="neighborsPerHop">The sampled neighbours per hop, the hop next to the batch's nodes first.</param>
    internal IEnumerable<GraphStep<T>> Batches(int epoch, int graphBatchSize, int[] neighborsPerHop)
    {
        _random = RandomHelper.CreateSeededRandom(unchecked((Seed * 31) + ((epoch + 1) * (int)0x9E3779B1u)));
        return _options.SamplerInUse switch
        {
            GraphSamplerType.WholeGraph => _trainingGraph is not null ? [_trainingGraph] : Chunks(_train, graphBatchSize).Select(Join),
            GraphSamplerType.Neighbors or GraphSamplerType.NeighborsWithRepeats => NeighborBatches(ForSampling(), neighborsPerHop),
            GraphSamplerType.Clusters => ClusterBatches(ForSampling()),
            GraphSamplerType.RandomSubgraph => RandomSubgraphs(ForSampling(), epoch),
            _ => CustomBatches(ForSampling(), epoch),
        };
    }

    private IEnumerable<GraphStep<T>> NeighborBatches(Sampling sampling, int[] neighborsPerHop)
    {
        bool joinRepeats = GraphModelGraph<T>.CountsWeights(_layers);
        foreach (var targets in Chunks(sampling.Nodes, _options.NodeBatchSize ?? 1))
        {
            var (nodes, graph) = _options.SamplerInUse == GraphSamplerType.Neighbors
                ? sampling.Neighbors.Sample(targets, neighborsPerHop, _random)
                : sampling.Neighbors.SampleWithRepeats(targets, neighborsPerHop, _random, joinRepeats);
            // The batch's own nodes come first. A sampled neighbour is only aggregated: its label is not used.
            yield return Step(sampling, nodes, graph, Enumerable.Range(0, targets.Length).ToArray());
        }
    }

    private IEnumerable<GraphStep<T>> ClusterBatches(Sampling sampling)
    {
        foreach (var clusters in Chunks(Enumerable.Range(0, sampling.Clusters.Length).ToArray(), _options.ClustersPerBatch ?? 1))
        {
            var nodes = clusters.SelectMany(cluster => sampling.Clusters[cluster]).ToArray();
            var labelled = sampling.LabelledRows(nodes);
            // Clusters without a training node have nothing to learn from.
            if (labelled.Length > 0) yield return Step(sampling, nodes, sampling.Edges.Part(nodes), labelled);
        }
    }

    private IEnumerable<GraphStep<T>> RandomSubgraphs(Sampling sampling, int epoch)
    {
        var sampler = sampling.Subgraphs ?? throw new InvalidOperationException("The subgraph sampler was not created.");
        int steps = GraphSubgraphSampler<T>.StepsPerEpoch(_options, sampling.Nodes.Length);
        for (int step = 0; step < steps; step++)
        {
            var nodes = sampler.ForStep(((long)epoch * steps) + step, _random);
            var labelled = sampling.LabelledRows(nodes);
            // Edges and frontiers can miss every training node when the held-out nodes are in the graph.
            if (labelled.Length == 0) continue;
            var graph = sampling.Edges.Part(nodes);
            if (sampler.NodeWeights is not { } nodeWeights || sampler.EdgeCorrections is not { } edgeCorrections)
            {
                yield return Step(sampling, nodes, graph, labelled);
                continue;
            }

            yield return Step(
                sampling, nodes, graph, labelled, GraphStepSource<T>.Column(labelled.Select(row => nodeWeights[nodes[row]])),
                new GraphStepSource<T>(
                    sampling.Graph, sampling.Edges, nodes, edgeCorrections,
                    GraphStepSource<T>.Column(nodes.Select(node => sampling.WeightSums[node]))));
        }
    }

    private IEnumerable<GraphStep<T>> CustomBatches(Sampling sampling, int epoch)
    {
        var sampler = _options.CustomSampler ?? throw new InvalidOperationException($"{nameof(_options.CustomSampler)} is not set.");
        var samples = sampler.SampleEpoch(sampling.Topology, Array.AsReadOnly(sampling.Nodes), epoch, _random)
            ?? throw Rejected(sampler, "returned null.");
        bool isEmpty = true;
        foreach (var sample in samples)
        {
            isEmpty = false;
            yield return CustomStep(sampling, sampler, sample ?? throw Rejected(sampler, "returned a null sample."));
        }

        if (isEmpty) throw Rejected(sampler, "returned no steps.");
    }

    private static GraphStep<T> CustomStep(Sampling sampling, IGraphSampler sampler, GraphSample sample)
    {
        int nodeCount = sampling.Edges.NodeCount;
        var nodes = sample.Nodes.ToArray();
        var rows = new Dictionary<int, int>();
        foreach (int node in nodes)
        {
            if (node < 0 || node >= nodeCount)
                throw Rejected(sampler, $"chose node {node}, but the nodes are numbered 0 to {nodeCount - 1}.");
            if (rows.ContainsKey(node)) throw Rejected(sampler, $"chose node {node} twice in one step.");
            rows.Add(node, rows.Count);
        }

        int Row(int node) => rows.TryGetValue(node, out int row)
            ? row
            : throw Rejected(sampler, $"uses node {node}, which is not among the nodes of the step.");

        if (sample.ScoredNodes.Count == 0) throw Rejected(sampler, "scored no node in a step.");
        if (sample.ScoredNodes.Distinct().Count() != sample.ScoredNodes.Count) throw Rejected(sampler, "scored a node twice in one step.");
        foreach (int node in sample.ScoredNodes)
        {
            Row(node);
            if (!sampling.IsTrainingNode(node))
                throw Rejected(sampler, $"scored node {node}, which is not a training node.");
        }

        if (sample.LossWeights is { } lossWeights
            && (lossWeights.Count != sample.ScoredNodes.Count || lossWeights.Any(weight => double.IsNaN(weight) || double.IsInfinity(weight))))
        {
            throw Rejected(sampler, $"needs one finite loss weight for each of the {sample.ScoredNodes.Count} scored nodes.");
        }

        return Step(
            sampling, nodes, CustomGraph(sampling, sampler, sample, Row), sample.ScoredNodes.Select(Row).ToArray(),
            sample.LossWeights is null ? null : GraphStepSource<T>.Column(sample.LossWeights));
    }

    private static Tensor<T> CustomGraph(Sampling sampling, IGraphSampler sampler, GraphSample sample, Func<int, int> row)
    {
        if (sample.Edges is not { } edges)
        {
            if (sample.EdgeWeights is not null) throw Rejected(sampler, $"set {nameof(sample.EdgeWeights)} without {nameof(sample.Edges)}.");
            return sampling.Edges.Part(sample.Nodes.ToArray());
        }

        double[] weights;
        if (sample.EdgeWeights is { } own)
        {
            if (own.Count != edges.Count || own.Any(weight => double.IsNaN(weight) || double.IsInfinity(weight)))
                throw Rejected(sampler, $"needs one finite weight for each of the {edges.Count} connections.");
            weights = own.ToArray();
        }
        else
        {
            weights = edges.Select(edge => sampling.Edges.WeightOf(edge.Target, edge.Source)
                ?? throw Rejected(
                    sampler, $"used a connection from node {edge.Source} to node {edge.Target}, which the graph does not have. "
                    + $"Set {nameof(sample.EdgeWeights)} to add connections.")).ToArray();
        }

        return GraphEdges<T>.Matrix(sample.Nodes.Count, edges.Select((edge, index) => (row(edge.Target), row(edge.Source), weights[index])).ToList());
    }

    private static InvalidOperationException Rejected(object part, string problem) => new($"{part.GetType().Name} {problem}");

    private static GraphStep<T> Step(
        Sampling sampling, int[] nodes, Tensor<T> graph, int[] labelled, Tensor<T>? rowWeights = null, GraphStepSource<T>? source = null)
        => new(
            BatchGather.Rows(sampling.Source.Features, nodes), graph, BatchGather.Rows(sampling.Source.Labels, nodes), labelled, [nodes.Length])
        {
            IsDirected = true, RowWeights = rowWeights, Source = source,
        };

    // Everything the samplers read, prepared once. Its random numbers come from the seed only.
    private Sampling ForSampling()
    {
        if (_sampling is not null) return _sampling;
        var random = RandomHelper.CreateSeededRandom(unchecked((Seed * 31) + (int)0x85EBCA6Bu));
        var source = _trainingGraph ?? Join(_train);
        var sampling = new Sampling(source, GraphModelGraph<T>.ForSampling(_layers, source.Graph));
        switch (_options.SamplerInUse)
        {
            case GraphSamplerType.NeighborsWithRepeats:
                sampling.Neighbors.KeepNeighbors(_options.MaxNeighborsKept ?? GraphTrainingOptions.DefaultMaxNeighborsKept, random);
                sampling.KeepConnectedNodes();
                break;
            case GraphSamplerType.Clusters:
                sampling.Clusters = Clusters(sampling, random);
                break;
            case GraphSamplerType.RandomSubgraph:
                sampling.Subgraphs = new GraphSubgraphSampler<T>(sampling.Edges, sampling.Nodes, _options, random);
                break;
        }

        return _sampling = sampling;
    }

    private int[][] Clusters(Sampling sampling, Random random)
    {
        int count = _options.ClusterCount ?? DefaultClusterCount;
        int nodes = sampling.Edges.NodeCount;
        IReadOnlyList<int> assigned;
        if (_options.ClusterAssignments is { } own)
        {
            assigned = _trainingGraphNodes is null ? own : _trainingGraphNodes.Select(node => own[node]).ToArray();
            if (_options.ClusterCount is null) count = own.Max() + 1;
        }
        else if (_options.Clusterer is { } clusterer)
        {
            assigned = clusterer.AssignClusters(sampling.Topology, count, random) ?? throw Rejected(clusterer, "returned null.");
            if (assigned.Count != nodes)
                throw Rejected(clusterer, $"returned {assigned.Count} numbers, but the training graph has {nodes} nodes.");
            if (assigned.Any(cluster => cluster < 0 || cluster >= count))
                throw Rejected(clusterer, $"returned a cluster outside 0 to {count - 1}.");
        }
        else
        {
            count = Math.Min(count, nodes);
            assigned = GraphClusterPartitioner.Assign(sampling.Edges.Targets(), sampling.Edges.Neighbors, nodes, count, random);
        }

        var clusters = Enumerable.Range(0, count).Select(_ => new List<int>()).ToArray();
        for (int node = 0; node < nodes; node++) clusters[assigned[node]].Add(node);
        return clusters.Select(cluster => cluster.ToArray()).ToArray();
    }

    // The training graph as the samplers see it.
    private sealed class Sampling
    {
        private readonly HashSet<int> _trainingNodes;
        private GraphTopology? _topology;
        private double[]? _weightSums;

        internal Sampling(GraphStep<T> source, Tensor<T> graph)
        {
            Source = source;
            Graph = graph;
            Edges = GraphEdges<T>.Of(graph);
            Nodes = source.LabelledRows ?? Enumerable.Range(0, Edges.NodeCount).ToArray();
            _trainingNodes = new HashSet<int>(Nodes);
            Neighbors = new GraphNeighborSampler<T>(Edges);
        }

        internal GraphStep<T> Source { get; }

        /// <summary>The graph whose rows list the nodes each node collects from.</summary>
        internal Tensor<T> Graph { get; }

        internal GraphEdges<T> Edges { get; }

        internal GraphNeighborSampler<T> Neighbors { get; }

        /// <summary>The training nodes.</summary>
        internal int[] Nodes { get; private set; }

        internal int[][] Clusters { get; set; } = [];

        internal GraphSubgraphSampler<T>? Subgraphs { get; set; }

        internal GraphTopology Topology => _topology ??= Edges.Topology();

        internal double[] WeightSums => _weightSums ??= Edges.WeightSums();

        internal bool IsTrainingNode(int node) => _trainingNodes.Contains(node);

        internal int[] LabelledRows(int[] nodes)
            => Enumerable.Range(0, nodes.Length).Where(row => IsTrainingNode(nodes[row])).ToArray();

        /// <summary>The program of the GraphSAGE authors does not learn from training nodes without neighbours.</summary>
        internal void KeepConnectedNodes()
        {
            Nodes = Nodes.Where(node => Edges.Degree(node) > 0).ToArray();
            if (Nodes.Length == 0)
            {
                throw new InvalidOperationException(
                    $"{nameof(GraphSamplerType)}.{nameof(GraphSamplerType.NeighborsWithRepeats)} leaves out training nodes without "
                    + "neighbours, and none has any.");
            }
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
                var hidden = _test.Concat(_unused).ToArray();
                // The validation nodes keep their order, so their rows only move up past the hidden ones.
                chosen = _validation.OrderBy(node => node).Select(node => node - hidden.Count(other => other < node)).ToArray();
                graph = _withoutTestNodes ??= PartOf(graph, Without(graph, _test.Concat(_unused)));
            }

            var predictions = predict(graph.Features, graph.Graph);
            return (BatchGather.Rows(graph.Features, chosen), BatchGather.Rows(graph.Labels, chosen), BatchGather.Rows(predictions, chosen));
        }

        return (
            Stack(chosen.Select(index => _graphs[index].Features).ToList()),
            Stack(chosen.Select(index => _graphs[index].Labels).ToList()),
            Stack(chosen.Select(index => predict(_graphs[index].Features, _graphs[index].Graph)).ToList()));
    }

    private static int[] Without(GraphStep<T> full, IEnumerable<int> hiddenNodes)
    {
        var hidden = new HashSet<int>(hiddenNodes);
        return Enumerable.Range(0, full.Features.Shape[0]).Where(node => !hidden.Contains(node)).ToArray();
    }

    // The graph of some of the nodes. The others leave no feature, label or connection behind.
    private GraphStep<T> PartOf(GraphStep<T> full, int[] kept)
    {
        var labelled = new HashSet<int>(_train);
        return new GraphStep<T>(
            BatchGather.Rows(full.Features, kept), GraphEdges<T>.Of(full.Graph).Part(kept), BatchGather.Rows(full.Labels, kept),
            Enumerable.Range(0, kept.Length).Where(row => labelled.Contains(kept[row])).ToArray(), [kept.Length]);
    }

    private IEnumerable<int[]> Chunks(int[] items, int size)
    {
        var order = (int[])items.Clone();
        if (_options.Shuffle != false) GraphSampling.Shuffle(order, _random);
        for (int start = 0; start < order.Length; start += size)
            yield return order.Skip(start).Take(size).ToArray();
    }

    private GraphSplitRows Split(int count)
    {
        var order = Enumerable.Range(0, count).ToArray();
        GraphSampling.Shuffle(order, _random);
        int heldOut = count < 3 ? 0 : Math.Max(1, (int)Math.Round(count * HeldOutShare));
        return new GraphSplitRows(
            order.Skip(2 * heldOut).ToArray(), order.Take(heldOut).ToArray(), order.Skip(heldOut).Take(heldOut).ToArray(), []);
    }

    private GraphSplitRows SplitNodes(GraphData<T> graph, int nodes)
    {
        bool hasSplitter = _preparation is { HasSplitter: true };
        if (graph.TrainMask is null && graph.ValMask is null && graph.TestMask is null)
            return hasSplitter && _preparation is not null ? _preparation.Split(_graphs[0].Features, _graphs[0].Labels, nodes) : Split(nodes);
        if (hasSplitter)
        {
            throw new InvalidOperationException(
                "The graph's masks already split its nodes, so the data splitter would be ignored. Remove the masks or the call to ConfigureDataSplitter.");
        }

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
        return new GraphSplitRows(train, validation, test, []);
    }

    private static int[] Selected(Tensor<T> mask, int nodes, string name)
    {
        if (mask.Length != nodes)
            throw new InvalidOperationException($"{name} has {mask.Length} entries but the graph has {nodes} nodes.");
        var values = mask.ToVector().ToArray();
        T zero = NumOps.Zero;
        return Enumerable.Range(0, nodes).Where(node => !EqualityComparer<T>.Default.Equals(values[node], zero)).ToArray();
    }

    private static GraphStep<T> Read(GraphData<T> graph, int index, int count, bool wholeGraphs, Tensor<T>? graphLabels)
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

        return new GraphStep<T>(features, adjacency, labels, null, [nodes]);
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
        if (edges.Length == 0) return GraphEdges<T>.Matrix(nodes, []);
        if (edges.Rank != 2 || (edges.Shape[0] != 2 && edges.Shape[1] != 2))
            throw new InvalidOperationException($"{name} needs an edge index of shape [edges, 2] or [2, edges].");
        if (edges.Shape[0] == 2 && edges.Shape[1] == 2)
        {
            throw new InvalidOperationException(
                $"{name} has an edge index of shape [2, 2], which can be read by row or by column. Set AdjacencyMatrix instead.");
        }

        var values = GraphTensorHelper.EdgeIndexToInt32(edges);
        var connections = new HashSet<(int, int)>();
        bool byRow = edges.Shape[1] == 2;
        int count = byRow ? edges.Shape[0] : edges.Shape[1];
        for (int edge = 0; edge < count; edge++)
        {
            int source = byRow ? values[2 * edge] : values[edge];
            int target = byRow ? values[(2 * edge) + 1] : values[count + edge];
            if (source < 0 || source >= nodes || target < 0 || target >= nodes)
                throw new InvalidOperationException($"{name} has an edge from {source} to {target} but only {nodes} nodes.");
            connections.Add((source, target));
        }

        return GraphEdges<T>.Matrix(nodes, connections.Select(edge => (edge.Item1, edge.Item2, 1.0)).ToList());
    }

    // One graph whose blocks are the given graphs, with no connection between them.
    private GraphStep<T> Join(int[] graphs)
    {
        if (graphs.Length == 1) return _graphs[graphs[0]];
        var parts = graphs.Select(index => _graphs[index]).ToList();
        return new GraphStep<T>(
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

}

/// <summary>Which nodes of a <see cref="GraphTrainingSet{T}"/> are meant.</summary>
internal enum GraphSplit
{
    Training,
    Validation,
    Test,
}
