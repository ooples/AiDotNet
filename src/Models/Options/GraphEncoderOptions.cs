using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Shared hyperparameters for the graph encoder networks — GraphSAGE, the Graph Isomorphism
/// Network and the Graph Attention Network.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These are the message-passing backbones a graph model is built from.
/// Each has its own way of combining a node's neighbours, but they all stack the same kind of
/// layer, so the number of layers is the one setting they share.
/// </para>
/// <para>
/// Deliberately separate from <see cref="GraphModelOptions"/>, which serves the graph TASK heads
/// (node classification, link prediction, graph classification). That base requires
/// <c>HiddenDim</c>, and these encoders do not all have one — GraphSAGE and the attention network
/// have none, and the isomorphism network calls its own <c>MlpHiddenDim</c>. Deriving them from a
/// base that requires a value they lack is precisely what made five earlier family bases throw at
/// their own members' published defaults.
/// </para>
/// </remarks>
public abstract class GraphEncoderOptions : ModelHyperparameterOptions, IRemembersSetOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Gets or sets the number of message-passing layers. Default: per model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many hops out from each node the model looks. Two layers
    /// means a node sees its neighbours and its neighbours' neighbours.</para>
    /// </remarks>
    public int NumLayers { get; set; }

    // A list for each layer only conflicts with a direction the user chose, not with the default.
    private GraphAggregationDirection _aggregationDirection = GraphAggregationDirection.Both;
    private bool _aggregationDirectionIsSet;

    /// <summary>
    /// Gets or sets which neighbours a node collects from in every graph layer. Default:
    /// <see cref="GraphAggregationDirection.Both"/>, because the authors' programs read every edge in both directions.
    /// </summary>
    /// <remarks>
    /// Layers that the architecture brings instead of the default ones keep their own direction, which is the nodes their
    /// edges point to.
    /// </remarks>
    [PaperDefault(GraphAggregationDirection.Both, Source = "GraphSAGE, GIN and GAT programs of the authors: all build undirected graphs")]
    public GraphAggregationDirection AggregationDirection
    {
        get => _aggregationDirection;
        set
        {
            _aggregationDirection = value;
            _aggregationDirectionIsSet = true;
        }
    }

    string IRemembersSetOptions.SetOptionNames
    {
        get => _aggregationDirectionIsSet ? nameof(AggregationDirection) : string.Empty;
        set => _aggregationDirectionIsSet = value.Split(',').Contains(nameof(AggregationDirection));
    }

    // Copying writes every property, which would make the direction look chosen.
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => ((IRemembersSetOptions)this).SetOptionNames = ((IRemembersSetOptions)source).SetOptionNames;

    /// <summary>
    /// Gets or sets a direction for each graph layer, the first layer first. Default: null, which uses
    /// <see cref="AggregationDirection"/> for all of them.
    /// </summary>
    /// <remarks>
    /// The number of entries must be the number of graph layers. Setting <see cref="AggregationDirection"/> as well is an
    /// error, because one of the two would have no effect.
    /// </remarks>
    public IReadOnlyList<GraphAggregationDirection>? LayerAggregationDirections { get; set; }

    /// <summary>Copies the directions, and whether they were set.</summary>
    internal void CopyDirectionsFrom(GraphEncoderOptions other)
    {
        _aggregationDirection = other._aggregationDirection;
        _aggregationDirectionIsSet = other._aggregationDirectionIsSet;
        LayerAggregationDirections = other.LayerAggregationDirections is null ? null : [.. other.LayerAggregationDirections];
    }

    /// <summary>The direction of one graph layer.</summary>
    /// <param name="layer">The layer, from 0.</param>
    /// <param name="layerCount">How many graph layers the network has.</param>
    internal GraphAggregationDirection DirectionOfLayer(int layer, int layerCount)
        => DirectionOfLayer(LayerAggregationDirections, AggregationDirection, layer, layerCount);

    internal static GraphAggregationDirection DirectionOfLayer(
        IReadOnlyList<GraphAggregationDirection>? directions, GraphAggregationDirection common, int layer, int layerCount)
    {
        if (directions is null) return common;
        if (directions.Count != layerCount)
        {
            throw new ArgumentException(
                $"{nameof(LayerAggregationDirections)} has {directions.Count} entries but the network has {layerCount} graph layers.",
                OptionsParameterName);
        }

        return directions[layer];
    }

    /// <summary>
    /// Throws if a dimension every graph encoder requires has been left unset.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="NumLayers"/> is zero or negative, which means the derived options
    /// class did not assign its published default.
    /// </exception>
    protected void ValidateCore()
    {
        Require(NumLayers, nameof(NumLayers));
        if (LayerAggregationDirections is not null && _aggregationDirectionIsSet)
        {
            throw new ArgumentException(
                $"Set {nameof(AggregationDirection)} or {nameof(LayerAggregationDirections)}, not both.", OptionsParameterName);
        }

        foreach (var direction in LayerAggregationDirections ?? [AggregationDirection])
        {
            if (!Enum.IsDefined(typeof(GraphAggregationDirection), direction))
                throw new ArgumentException($"{direction} is not a {nameof(GraphAggregationDirection)}.", OptionsParameterName);
        }
    }
}
