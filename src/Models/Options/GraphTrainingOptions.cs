namespace AiDotNet.Models.Options;

/// <summary>
/// How a build trains on the graphs of a graph data loader.
/// </summary>
/// <remarks>
/// <para>
/// By default every step uses the whole graph, or a batch of whole graphs when the loader holds several. With
/// <see cref="NodeBatchSize"/> each step learns from that many nodes and a sample of their neighbours instead, which
/// keeps the memory of a step small on a large graph.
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
        NodeBatchSize = other.NodeBatchSize;
        NeighborSampleSizes = other.NeighborSampleSizes is null ? null : [.. other.NeighborSampleSizes];
        Shuffle = other.Shuffle;
        HideHeldOutNodes = other.HideHeldOutNodes;
    }

    /// <summary>
    /// Gets or sets how many training nodes a step learns from. Default: null, which uses the whole graph in every step.
    /// </summary>
    public int? NodeBatchSize { get; set; }

    /// <summary>
    /// Gets or sets how many neighbours each graph layer samples per node, the layer next to the input first; -1 takes all
    /// of them and the last entry repeats for further layers. Default: null, which uses the model's own sizes, or every
    /// neighbour for a model without any.
    /// </summary>
    /// <remarks>Needs <see cref="NodeBatchSize"/>.</remarks>
    public int[]? NeighborSampleSizes { get; set; }

    /// <summary>
    /// Gets or sets whether the nodes or graphs come in a new order each epoch. Default: null, which means true.
    /// </summary>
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

    /// <summary>Checks the values.</summary>
    /// <exception cref="ArgumentException">A value is out of range or needs another one that is not set.</exception>
    public void Validate()
    {
        if (NodeBatchSize is <= 0)
            throw new ArgumentException("NodeBatchSize must be positive when set.", nameof(NodeBatchSize));
        if (NeighborSampleSizes is null) return;
        if (NeighborSampleSizes.Length == 0 || NeighborSampleSizes.Any(size => size != -1 && size <= 0))
        {
            throw new ArgumentException(
                "NeighborSampleSizes needs at least one entry, each positive or -1 for all neighbours.", nameof(NeighborSampleSizes));
        }

        if (NodeBatchSize is null)
        {
            throw new ArgumentException(
                "NeighborSampleSizes only applies to batches of nodes. Set NodeBatchSize too, or leave it out to train on whole graphs.",
                nameof(NeighborSampleSizes));
        }
    }
}
