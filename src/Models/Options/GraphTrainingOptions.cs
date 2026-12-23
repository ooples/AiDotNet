using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// How a build trains on the graphs of a graph data loader.
/// </summary>
/// <remarks>
/// <para>
/// By default every step uses the whole graph, or a batch of whole graphs when the loader holds several. With
/// <see cref="NodeBatchSize"/> each step learns from that many nodes and a sample of their neighbours instead, which
/// keeps the memory of a step small on a large graph. <see cref="Sampler"/> offers other ways to split a graph into steps.
/// </para>
/// <para>
/// A setting that the chosen sampler does not use is an error, so that no setting is ignored.
/// </para>
/// <para><b>For Beginners:</b> Leave everything at its default for small graphs. For a graph too large for memory, set
/// <see cref="NodeBatchSize"/> to a few hundred.</para>
/// </remarks>
public class GraphTrainingOptions : ModelOptions
{
    /// <summary>Creates options that train on whole graphs.</summary>
    public GraphTrainingOptions() { }

    /// <summary>Copies the options.</summary>
    /// <param name="other">The options to copy.</param>
    public GraphTrainingOptions(GraphTrainingOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Sampler = other.Sampler;
        NodeBatchSize = other.NodeBatchSize;
        NeighborSampleSizes = other.NeighborSampleSizes is null ? null : [.. other.NeighborSampleSizes];
        MaxNeighborsKept = other.MaxNeighborsKept;
        ClusterCount = other.ClusterCount;
        ClustersPerBatch = other.ClustersPerBatch;
        ClusterAssignments = other.ClusterAssignments is null ? null : [.. other.ClusterAssignments];
        Clusterer = other.Clusterer;
        SubgraphMethod = other.SubgraphMethod;
        SubgraphSize = other.SubgraphSize;
        WalkLength = other.WalkLength;
        FrontierSize = other.FrontierSize;
        MaxFrontierDegree = other.MaxFrontierDegree;
        SampleCoverage = other.SampleCoverage;
        StepsPerEpoch = other.StepsPerEpoch;
        CustomSampler = other.CustomSampler;
        Shuffle = other.Shuffle;
        HideHeldOutNodes = other.HideHeldOutNodes;
        ResumeFromLatestCheckpoint = other.ResumeFromLatestCheckpoint;
    }

    /// <summary>
    /// Gets or sets which part of the graph each step uses. Default: null, which means
    /// <see cref="GraphSamplerType.Neighbors"/> when <see cref="NodeBatchSize"/> is set and
    /// <see cref="GraphSamplerType.WholeGraph"/> otherwise.
    /// </summary>
    public GraphSamplerType? Sampler { get; set; }

    /// <summary>
    /// Gets or sets how many training nodes a step learns from. Default: null, which uses the whole graph in every step.
    /// </summary>
    /// <remarks>Needed by <see cref="GraphSamplerType.Neighbors"/> and <see cref="GraphSamplerType.NeighborsWithRepeats"/>.</remarks>
    public int? NodeBatchSize { get; set; }

    /// <summary>
    /// Gets or sets how many neighbours each graph layer samples per node, the layer next to the input first; -1 takes all
    /// of them and the last entry repeats for further layers. Default: null, which uses the model's own sizes, or every
    /// neighbour for a model without any.
    /// </summary>
    /// <remarks>
    /// Needs <see cref="NodeBatchSize"/>. <see cref="GraphSamplerType.NeighborsWithRepeats"/> draws a fixed number, so it does
    /// not take -1.
    /// </remarks>
    public int[]? NeighborSampleSizes { get; set; }

    /// <summary>
    /// Gets or sets to how many neighbours each node's list is cut, or filled up by repeating some, before
    /// <see cref="GraphSamplerType.NeighborsWithRepeats"/> draws from it. Default: null, which means 128, as in the program of
    /// the GraphSAGE authors.
    /// </summary>
    public int? MaxNeighborsKept { get; set; }

    /// <summary>
    /// Gets or sets into how many clusters <see cref="GraphSamplerType.Clusters"/> divides the graph. Default: null, which
    /// means 50, as in the program of the Cluster-GCN authors, or as many as <see cref="ClusterAssignments"/> has.
    /// </summary>
    public int? ClusterCount { get; set; }

    /// <summary>
    /// Gets or sets how many clusters a step joins. The connections between them are kept. Default: null, which means 1.
    /// </summary>
    public int? ClustersPerBatch { get; set; }

    /// <summary>
    /// Gets or sets the cluster of each node of the graph, numbered from 0, when you have divided the graph yourself.
    /// Default: null, which lets <see cref="Clusterer"/> or the built-in method divide it.
    /// </summary>
    /// <remarks>
    /// The list covers all nodes of the graph, also held-out ones. With <see cref="ClusterCount"/> every number must be below
    /// it, and a cluster may stay empty.
    /// </remarks>
    public IReadOnlyList<int>? ClusterAssignments { get; set; }

    /// <summary>
    /// Gets or sets your own method to divide the graph into clusters. Default: null, which uses a built-in method that keeps
    /// the clusters about equally large and cuts few connections.
    /// </summary>
    /// <remarks>
    /// The Cluster-GCN authors divide the graph with the METIS library. The built-in method works in the same way, but gives
    /// other clusters. To use theirs, pass them as <see cref="ClusterAssignments"/>.
    /// </remarks>
    public IGraphClusterer? Clusterer { get; set; }

    /// <summary>
    /// Gets or sets how <see cref="GraphSamplerType.RandomSubgraph"/> chooses nodes. Default: null, which means
    /// <see cref="GraphSubgraphMethod.RandomWalks"/>.
    /// </summary>
    public GraphSubgraphMethod? SubgraphMethod { get; set; }

    /// <summary>
    /// Gets or sets the size of a random subgraph: the number of draws for <see cref="GraphSubgraphMethod.Nodes"/> and
    /// <see cref="GraphSubgraphMethod.Frontier"/>, of connections for <see cref="GraphSubgraphMethod.Edges"/> and of walks for
    /// <see cref="GraphSubgraphMethod.RandomWalks"/>. <see cref="GraphSamplerType.RandomSubgraph"/> needs it, because the
    /// GraphSAINT authors choose it for each graph.
    /// </summary>
    /// <remarks>A node that is drawn more than once is in the subgraph once.</remarks>
    public int? SubgraphSize { get; set; }

    /// <summary>
    /// Gets or sets how many steps each walk of <see cref="GraphSubgraphMethod.RandomWalks"/> takes. Default: null, which
    /// means 2.
    /// </summary>
    public int? WalkLength { get; set; }

    /// <summary>
    /// Gets or sets how many nodes move through the graph for <see cref="GraphSubgraphMethod.Frontier"/>, which needs it. The
    /// GraphSAINT authors use 1000 to 3000.
    /// </summary>
    public int? FrontierSize { get; set; }

    /// <summary>
    /// Gets or sets the number of connections above which a node of <see cref="GraphSubgraphMethod.Frontier"/> is not chosen
    /// any more often. Default: null, which means 100000.
    /// </summary>
    public int? MaxFrontierDegree { get; set; }

    /// <summary>
    /// Gets or sets how often, on average, each training node is drawn before training to measure how often nodes and
    /// connections occur in random subgraphs. Default: null, which means 50. With 0 the loss and the connections are not
    /// corrected.
    /// </summary>
    /// <remarks>
    /// The correction of a connection is a factor on its weight. Attention, the maximum and the LSTM do not add up weights, so
    /// with them only the loss is corrected.
    /// </remarks>
    public int? SampleCoverage { get; set; }

    /// <summary>
    /// Gets or sets how many random subgraphs an epoch has. Default: null, which means the training nodes divided by the
    /// nodes drawn for a subgraph, rounded up.
    /// </summary>
    public int? StepsPerEpoch { get; set; }

    /// <summary>
    /// Gets or sets your own sampler, which <see cref="GraphSamplerType.Custom"/> needs. Default: null.
    /// </summary>
    public IGraphSampler? CustomSampler { get; set; }

    /// <summary>
    /// Gets or sets whether the nodes, clusters or graphs come in a new order each epoch. Default: null, which means true.
    /// </summary>
    /// <remarks>
    /// Random subgraphs and the steps of your own sampler have no order to shuffle, so setting it for them is an error.
    /// </remarks>
    public bool? Shuffle { get; set; }

    /// <summary>
    /// Gets or sets whether the validation and test nodes of a single graph are absent from training, together with their
    /// features and connections. Default: null, which follows the model's paper.
    /// </summary>
    /// <remarks>
    /// <para>
    /// GraphSAGE hides them, because its paper learns on one part of a graph and predicts on nodes it has never seen. Set
    /// this to false to let training see their features and connections, as GCN does in its paper. Their labels are never
    /// used for training either way.
    /// </para>
    /// <para>
    /// With null or false, validation uses the full graph, as the papers' programs do. Test nodes can then not change any
    /// weight during training, but the features of a test node next to a validation node can affect which epoch is kept.
    /// Setting this to true also hides the test nodes during validation, which rules that out. The final test score and
    /// later predictions always use the full graph. Nodes that no mask selects stay in training without their labels.
    /// Several graphs are held out as a whole, so this changes nothing for them.
    /// </para>
    /// </remarks>
    public bool? HideHeldOutNodes { get; set; }

    /// <summary>
    /// Gets or sets whether the build goes on from the latest checkpoint of an interrupted training. Default: false.
    /// </summary>
    /// <remarks>
    /// <para>
    /// It needs a checkpoint manager, and starts from the beginning when that has no checkpoint yet. The build ends with the
    /// same weights as one that was never interrupted: the checkpoint also holds the state of the optimizer, its schedule and
    /// early stopping, the best epoch so far and all random numbers.
    /// </para>
    /// <para>
    /// Settings and data must be those of the interrupted build; other ones are an error. Only the number of epochs may
    /// change. A sampler, clusterer or layer of your own that keeps random numbers of its own cannot be continued exactly,
    /// and the build then says so among its training notices.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on if a long training may be stopped, for example by a restart of the computer.
    /// Running the same program again then continues where it stopped.</para>
    /// </remarks>
    public bool ResumeFromLatestCheckpoint { get; set; }

    /// <summary>Checks the values.</summary>
    /// <exception cref="ArgumentException">A value is out of range or needs another one that is not set.</exception>
    public void Validate()
    {
        var sampler = SamplerInUse;
        void OnlyFor(object? value, string name, params GraphSamplerType[] samplers)
        {
            if (value is null || samplers.Contains(sampler)) return;
            throw new ArgumentException(
                $"{name} only applies to {nameof(Sampler)} = {string.Join(" or ", samplers)}, but the sampler is {sampler}.", name);
        }

        void OnlyForMethod(object? value, string name, GraphSubgraphMethod method)
        {
            OnlyFor(value, name, GraphSamplerType.RandomSubgraph);
            if (value is null || (SubgraphMethod ?? GraphSubgraphMethod.RandomWalks) == method) return;
            throw new ArgumentException($"{name} only applies to {nameof(SubgraphMethod)} = {method}.", name);
        }

        static void Positive(int? value, string name, int least = 1)
        {
            if (value < least) throw new ArgumentException($"{name} must be at least {least} when set.", name);
        }

        void Needed(object? value, string name, string choice)
        {
            if (value is null) throw new ArgumentException($"{choice} needs {name}.", name);
        }

        if (!Enum.IsDefined(typeof(GraphSamplerType), sampler)) throw new ArgumentException($"Unknown sampler {sampler}.", nameof(Sampler));
        if (SubgraphMethod is { } unknown && !Enum.IsDefined(typeof(GraphSubgraphMethod), unknown))
            throw new ArgumentException($"Unknown subgraph method {unknown}.", nameof(SubgraphMethod));

        Positive(NodeBatchSize, nameof(NodeBatchSize));
        OnlyFor(NodeBatchSize, nameof(NodeBatchSize), GraphSamplerType.Neighbors, GraphSamplerType.NeighborsWithRepeats);
        if (sampler is GraphSamplerType.Neighbors or GraphSamplerType.NeighborsWithRepeats)
            Needed(NodeBatchSize, nameof(NodeBatchSize), $"{nameof(Sampler)} = {sampler}");
        if (NeighborSampleSizes is not null
            && (NeighborSampleSizes.Length == 0 || NeighborSampleSizes.Any(size => size != -1 && size <= 0)))
        {
            throw new ArgumentException(
                "NeighborSampleSizes needs at least one entry, each positive or -1 for all neighbours.", nameof(NeighborSampleSizes));
        }

        if (NeighborSampleSizes is not null && NodeBatchSize is null)
        {
            throw new ArgumentException(
                "NeighborSampleSizes only applies to batches of nodes. Set NodeBatchSize too, or leave it out to train on whole graphs.",
                nameof(NeighborSampleSizes));
        }

        Positive(MaxNeighborsKept, nameof(MaxNeighborsKept));
        OnlyFor(MaxNeighborsKept, nameof(MaxNeighborsKept), GraphSamplerType.NeighborsWithRepeats);
        if (sampler == GraphSamplerType.NeighborsWithRepeats && NeighborSampleSizes is not null
            && NeighborSampleSizes.Any(size => size == -1 || size > (MaxNeighborsKept ?? DefaultMaxNeighborsKept)))
        {
            throw new ArgumentException(
                $"With {nameof(GraphSamplerType.NeighborsWithRepeats)} each entry of NeighborSampleSizes is from 1 to MaxNeighborsKept "
                + $"({MaxNeighborsKept ?? DefaultMaxNeighborsKept}).", nameof(NeighborSampleSizes));
        }

        Positive(ClusterCount, nameof(ClusterCount));
        Positive(ClustersPerBatch, nameof(ClustersPerBatch));
        OnlyFor(ClusterCount, nameof(ClusterCount), GraphSamplerType.Clusters);
        OnlyFor(ClustersPerBatch, nameof(ClustersPerBatch), GraphSamplerType.Clusters);
        OnlyFor(ClusterAssignments, nameof(ClusterAssignments), GraphSamplerType.Clusters);
        OnlyFor(Clusterer, nameof(Clusterer), GraphSamplerType.Clusters);
        if (ClusterAssignments is not null)
        {
            if (Clusterer is not null)
                throw new ArgumentException("Set ClusterAssignments or Clusterer, not both.", nameof(Clusterer));
            if (ClusterAssignments.Any(cluster => cluster < 0))
                throw new ArgumentException("ClusterAssignments numbers the clusters from 0; it has a negative number.", nameof(ClusterAssignments));
            if (ClusterCount is int count && ClusterAssignments.Any(cluster => cluster >= count))
            {
                throw new ArgumentException(
                    $"ClusterAssignments has a cluster number of {count} or higher, but ClusterCount is {count}.", nameof(ClusterAssignments));
            }
        }

        bool draws = sampler == GraphSamplerType.RandomSubgraph;
        var method = SubgraphMethod ?? GraphSubgraphMethod.RandomWalks;
        OnlyFor(SubgraphMethod, nameof(SubgraphMethod), GraphSamplerType.RandomSubgraph);
        OnlyFor(SubgraphSize, nameof(SubgraphSize), GraphSamplerType.RandomSubgraph);
        OnlyFor(SampleCoverage, nameof(SampleCoverage), GraphSamplerType.RandomSubgraph);
        OnlyFor(StepsPerEpoch, nameof(StepsPerEpoch), GraphSamplerType.RandomSubgraph);
        OnlyForMethod(WalkLength, nameof(WalkLength), GraphSubgraphMethod.RandomWalks);
        OnlyForMethod(FrontierSize, nameof(FrontierSize), GraphSubgraphMethod.Frontier);
        OnlyForMethod(MaxFrontierDegree, nameof(MaxFrontierDegree), GraphSubgraphMethod.Frontier);
        if (draws) Needed(SubgraphSize, nameof(SubgraphSize), $"{nameof(Sampler)} = {sampler}");
        if (draws && method == GraphSubgraphMethod.Frontier) Needed(FrontierSize, nameof(FrontierSize), $"{nameof(SubgraphMethod)} = {method}");
        Positive(SubgraphSize, nameof(SubgraphSize));
        Positive(WalkLength, nameof(WalkLength), least: 0);
        Positive(FrontierSize, nameof(FrontierSize));
        Positive(MaxFrontierDegree, nameof(MaxFrontierDegree));
        Positive(SampleCoverage, nameof(SampleCoverage), least: 0);
        Positive(StepsPerEpoch, nameof(StepsPerEpoch));
        if (FrontierSize > SubgraphSize)
            throw new ArgumentException("FrontierSize must not be larger than SubgraphSize, which includes it.", nameof(FrontierSize));

        OnlyFor(CustomSampler, nameof(CustomSampler), GraphSamplerType.Custom);
        if (sampler == GraphSamplerType.Custom) Needed(CustomSampler, nameof(CustomSampler), $"{nameof(Sampler)} = {sampler}");
        OnlyFor(
            Shuffle, nameof(Shuffle), GraphSamplerType.WholeGraph, GraphSamplerType.Neighbors, GraphSamplerType.NeighborsWithRepeats,
            GraphSamplerType.Clusters);
    }

    internal const int DefaultMaxNeighborsKept = 128;

    /// <summary>The sampler after applying the default.</summary>
    internal GraphSamplerType SamplerInUse
        => Sampler ?? (NodeBatchSize is null ? GraphSamplerType.WholeGraph : GraphSamplerType.Neighbors);
}
