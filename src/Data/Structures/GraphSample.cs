namespace AiDotNet.Data.Structures;

/// <summary>
/// The part of a graph that one training step uses, as your own <see cref="AiDotNet.Interfaces.IGraphSampler"/> chose it.
/// </summary>
public sealed class GraphSample
{
    /// <summary>Creates a sample with every connection between its nodes.</summary>
    /// <param name="nodes">The nodes in the step, each once.</param>
    /// <param name="scoredNodes">Those of them whose labels the step learns from. They must be training nodes.</param>
    public GraphSample(IReadOnlyList<int> nodes, IReadOnlyList<int> scoredNodes)
    {
        Nodes = nodes ?? throw new ArgumentNullException(nameof(nodes));
        ScoredNodes = scoredNodes ?? throw new ArgumentNullException(nameof(scoredNodes));
    }

    /// <summary>Gets the nodes in the step.</summary>
    public IReadOnlyList<int> Nodes { get; }

    /// <summary>Gets the nodes whose labels the step learns from.</summary>
    public IReadOnlyList<int> ScoredNodes { get; }

    /// <summary>
    /// Gets or sets the connections to use, as pairs of the collecting node and the node it collects from. The weights of a
    /// repeated pair add up. Default: null, which keeps every connection between the nodes.
    /// </summary>
    public IReadOnlyList<(int Target, int Source)>? Edges { get; set; }

    /// <summary>
    /// Gets or sets one weight for each entry of <see cref="Edges"/>. Default: null, which uses the weights of the graph.
    /// </summary>
    /// <remarks>
    /// The network scales them as it would scale the weights of a whole graph. To have your weights used as they are, turn
    /// the network's own scaling off, for example with GraphNormalization.None and AddSelfLoops = false for
    /// GraphNeuralNetwork.
    /// </remarks>
    public IReadOnlyList<double>? EdgeWeights { get; set; }

    /// <summary>
    /// Gets or sets one weight for each entry of <see cref="ScoredNodes"/>: the step's loss is then the weighted sum of the
    /// nodes' losses. Default: null, which takes their mean.
    /// </summary>
    public IReadOnlyList<double>? LossWeights { get; set; }
}
