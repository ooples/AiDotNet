using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings of the graph convolutional network. The defaults are those of the authors' program (tkipf/gcn, train.py).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults reproduce the published model for the Cora citation graph. For your own data,
/// change <see cref="NodeFeatureSize"/> and <see cref="NumClasses"/> first. The program also scales each node's features to
/// a sum of 1 before training; do that yourself if your features are word counts.</para>
/// </remarks>
public class GraphNeuralNetworkOptions : NeuralNetworkOptions, IRemembersSetOptions, IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with default values.</summary>
    public GraphNeuralNetworkOptions() { }

    /// <summary>Initializes a new instance by copying every property from another instance.</summary>
    /// <param name="other">The instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    /// <remarks>
    /// This lives here, next to the properties, so a property added below is added a line away from
    /// the place that has to copy it. GraphNeuralNetwork used to enumerate the list by hand in a
    /// private CopyOptions, where a new property was simply dropped from every clone -- the clone
    /// silently reverting to the default while the original kept the configured value.
    /// Seed comes from the base and is copied for the same reason: it is not declared in this file.
    /// </remarks>
    public GraphNeuralNetworkOptions(GraphNeuralNetworkOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        NodeFeatureSize = other.NodeFeatureSize;
        NumClasses = other.NumClasses;
        HiddenSize = other.HiddenSize;
        NumLayers = other.NumLayers;
        DropoutRate = other.DropoutRate;
        LearningRate = other.LearningRate;
        L2Regularization = other.L2Regularization;
        UseBias = other.UseBias;
        AddSelfLoops = other.AddSelfLoops;
        AdjacencyNormalization = other.AdjacencyNormalization;
        DiagonalEnhancement = other.DiagonalEnhancement;
        HiddenActivation = other.HiddenActivation;
        OutputActivation = other.OutputActivation;
        MaxGradNorm = other.MaxGradNorm;
        _aggregationDirection = other._aggregationDirection;
        _aggregationDirectionIsSet = other._aggregationDirectionIsSet;
        LayerAggregationDirections = other.LayerAggregationDirections is null ? null : [.. other.LayerAggregationDirections];
    }

    /// <summary>Gets or sets the number of input features per node.</summary>
    /// <remarks>The default of 1433 matches the paper's Cora configuration.</remarks>
    [PaperDefault(1433, Source = "Kipf and Welling 2017, Table 1: Cora has 1,433 features")]
    public int NodeFeatureSize { get; set; } = 1433;

    /// <summary>Gets or sets the number of output classes.</summary>
    /// <remarks>The default of 7 matches the Cora dataset.</remarks>
    [PaperDefault(7, Source = "Kipf and Welling 2017, Table 1: Cora has 7 classes")]
    public int NumClasses { get; set; } = 7;

    /// <summary>Gets or sets the hidden feature width.</summary>
    /// <remarks>The original GCN uses 16 hidden units.</remarks>
    [PaperDefault(16, Source = "tkipf/gcn train.py, --hidden1")]
    public int HiddenSize { get; set; } = 16;

    /// <summary>Gets or sets the total number of graph-convolutional layers.</summary>
    /// <remarks>The original GCN uses two graph-convolutional layers.</remarks>
    [PaperDefault(2, Source = "tkipf/gcn models.py, class GCN")]
    public int NumLayers { get; set; } = 2;

    /// <summary>Gets or sets the dropout probability.</summary>
    /// <remarks>The paper uses a dropout rate of 0.5.</remarks>
    [PaperDefault(0.5, Source = "tkipf/gcn train.py, --dropout")]
    public double DropoutRate { get; set; } = 0.5;

    /// <summary>Gets or sets the Adam learning rate.</summary>
    /// <remarks>The paper uses a learning rate of 0.01.</remarks>
    [PaperDefault(0.01, Source = "tkipf/gcn train.py, --learning_rate")]
    public double LearningRate { get; set; } = 0.01;

    /// <summary>Gets or sets the L2 regularization strength on the first graph layer; the others have none.</summary>
    /// <remarks>
    /// The authors add strength / 2 times the sum of the squared weights (and biases, if used) to the loss. The loss that
    /// training reports does not include it.
    /// </remarks>
    [PaperDefault(5e-4, Source = "tkipf/gcn train.py, --weight_decay, applied to layers[0] in models.py")]
    public double L2Regularization { get; set; } = 5e-4;

    /// <summary>Gets or sets whether graph-convolutional layers include trainable biases.</summary>
    /// <remarks>
    /// Disabled by default because the original GCN reference implementation constructs both
    /// graph-convolutional layers with <c>bias=False</c>. Enable this for bias-augmented variants.
    /// </remarks>
    public bool UseBias { get; set; }

    /// <summary>Gets or sets whether every node is connected to itself before the graph is scaled. Default: true.</summary>
    /// <remarks>
    /// 1 is added to the diagonal, also where the graph already has a self-loop, as in the authors' program. Turn this off
    /// when the graph you set is already prepared.
    /// </remarks>
    [PaperDefault(true, Source = "tkipf/gcn utils.py, preprocess_adj: adj + eye")]
    public bool AddSelfLoops { get; set; } = true;

    /// <summary>Gets or sets how the connection weights are scaled. Default: <see cref="GraphNormalization.Symmetric"/>.</summary>
    /// <remarks>
    /// <see cref="GraphNormalization.Custom"/> uses the object given to the network's constructor or its
    /// <c>CustomNormalization</c> property.
    /// </remarks>
    [PaperDefault(GraphNormalization.Symmetric, Source = "tkipf/gcn utils.py, normalize_adj")]
    public GraphNormalization AdjacencyNormalization { get; set; } = GraphNormalization.Symmetric;

    /// <summary>Gets or sets how much of the scaled graph's diagonal is added once more. Default: 0.</summary>
    /// <remarks>
    /// Cluster-GCN (Chiang et al. 2019) uses 1 together with <see cref="GraphNormalization.Row"/>, so that a node keeps more
    /// of its own features in deep networks.
    /// </remarks>
    [PaperDefault(0.0, Source = "tkipf/gcn does not enhance the diagonal")]
    public double DiagonalEnhancement { get; set; }

    /// <summary>Gets or sets the activation after every graph layer but the last. Default: ReLU.</summary>
    /// <remarks>For a function of your own, use the network's constructor instead.</remarks>
    [PaperDefault(ActivationFunction.ReLU, Source = "tkipf/gcn models.py, act=tf.nn.relu")]
    public ActivationFunction HiddenActivation { get; set; } = ActivationFunction.ReLU;

    /// <summary>Gets or sets the activation after the last graph layer. Default: Identity, which returns scores.</summary>
    /// <remarks>
    /// The default loss follows this choice: it applies the softmax or sigmoid to scores itself, and expects probabilities
    /// after any other activation. A softmax of the scores gives class probabilities.
    /// </remarks>
    [PaperDefault(ActivationFunction.Identity, Source = "tkipf/gcn models.py, act=lambda x: x")]
    public ActivationFunction OutputActivation { get; set; } = ActivationFunction.Identity;

    /// <summary>Gets or sets the largest norm of all gradients together. Default: 0, which does not clip.</summary>
    [PaperDefault(0.0, Source = "tkipf/gcn does not clip gradients")]
    public double MaxGradNorm { get; set; }

    // A list for each layer only conflicts with a direction the user chose, not with the default.
    private GraphAggregationDirection _aggregationDirection = GraphAggregationDirection.Both;
    private bool _aggregationDirectionIsSet;

    /// <summary>
    /// Gets or sets which neighbours a node collects from in every graph layer. Default:
    /// <see cref="GraphAggregationDirection.Both"/>, because the authors' program reads every edge in both directions.
    /// </summary>
    /// <remarks>
    /// Layers that the architecture brings instead of the default ones use the graph as it is: a node collects from the
    /// nodes its edges point to.
    /// </remarks>
    [PaperDefault(GraphAggregationDirection.Both, Source = "tkipf/gcn utils.py builds an undirected graph")]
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
    /// The number of entries must be <see cref="NumLayers"/>. Setting <see cref="AggregationDirection"/> as well is an error,
    /// because one of the two would have no effect.
    /// </remarks>
    public IReadOnlyList<GraphAggregationDirection>? LayerAggregationDirections { get; set; }

    /// <summary>Throws when a setting cannot be used.</summary>
    internal void RequireValid()
    {
        RequireThat(NodeFeatureSize > 0, nameof(NodeFeatureSize), "must be positive");
        RequireThat(NumClasses > 0, nameof(NumClasses), "must be positive");
        RequireThat(HiddenSize > 0, nameof(HiddenSize), "must be positive");
        RequireThat(NumLayers > 0, nameof(NumLayers), "must be positive");
        RequireThat(DropoutRate >= 0.0 && DropoutRate < 1.0, nameof(DropoutRate), "must be at least 0 and below 1");
        RequireThat(LearningRate > 0.0 && !double.IsInfinity(LearningRate), nameof(LearningRate), "must be positive");
        RequireThat(L2Regularization >= 0.0 && !double.IsInfinity(L2Regularization), nameof(L2Regularization), "must be 0 or more");
        RequireThat(MaxGradNorm >= 0.0 && !double.IsInfinity(MaxGradNorm), nameof(MaxGradNorm), "must be 0 or more");
        RequireThat(
            !double.IsNaN(DiagonalEnhancement) && !double.IsInfinity(DiagonalEnhancement), nameof(DiagonalEnhancement), "must be finite");
        RequireThat(Enum.IsDefined(typeof(GraphNormalization), AdjacencyNormalization), nameof(AdjacencyNormalization), "is unknown");
        RequireThat(
            (LayerAggregationDirections ?? [AggregationDirection]).All(d => Enum.IsDefined(typeof(GraphAggregationDirection), d)),
            LayerAggregationDirections is null ? nameof(AggregationDirection) : nameof(LayerAggregationDirections),
            "contains an unknown direction");
        RequireThat(
            LayerAggregationDirections is null || LayerAggregationDirections.Count == NumLayers,
            nameof(LayerAggregationDirections), $"must have one entry for each of the {NumLayers} graph layers");
        RequireThat(
            LayerAggregationDirections is null || !_aggregationDirectionIsSet,
            nameof(LayerAggregationDirections), $"cannot be combined with {nameof(AggregationDirection)}");
    }

    private static void RequireThat(bool condition, string option, string rule)
    {
        if (!condition) throw new ArgumentException($"{nameof(GraphNeuralNetworkOptions)}.{option} {rule}.", "options");
    }
}
