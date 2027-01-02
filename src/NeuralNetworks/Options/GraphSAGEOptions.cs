using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="GraphSAGENetwork{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> GraphSAGE learns by sampling a node's neighbours and aggregating them,
/// which lets it handle graphs too large to hold in memory at once. The values here are the ones
/// it ships with, so you can use the model without configuring anything.
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Hamilton et al. 2017 (GraphSAGE): authors' recipe does not apply global gradient norm clipping")]
public class GraphSAGEOptions : GraphEncoderOptions
{
    /// <summary>Initializes a new instance carrying the model's published defaults.</summary>
    public GraphSAGEOptions()
    {
        AggregatorType = SAGEAggregatorType.Mean;
        NumLayers = 2;
        Normalize = true;
        DropoutRate = 0.0;
        MaxGradNorm = 0.0;
    }

    /// <summary>Initializes a new instance by copying another instance.</summary>
    /// <param name="other">The instance to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public GraphSAGEOptions(GraphSAGEOptions other)
    {
        if (other is null)
        {
            throw new ArgumentNullException(nameof(other));
        }

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        AggregatorType = other.AggregatorType;
        NumLayers = other.NumLayers;
        Normalize = other.Normalize;
        DropoutRate = other.DropoutRate;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        HiddenSize = other.HiddenSize;
        ConcatenateNeighbors = other.ConcatenateNeighbors;
        UseBias = other.UseBias;
        PoolingHiddenSize = other.PoolingHiddenSize;
        LstmHiddenSize = other.LstmHiddenSize;
        NormalizeLayers = other.NormalizeLayers;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        DecayInnerAggregatorWeights = other.DecayInnerAggregatorWeights;
        GradientClipValue = other.GradientClipValue;
        NeighborSampleSizes = other.NeighborSampleSizes is null ? [] : [.. other.NeighborSampleSizes];
    }

    /// <summary>
    /// Gets or sets how a node's sampled neighbours are combined.
    /// Default: <see cref="SAGEAggregatorType.Mean"/>.
    /// </summary>
    public SAGEAggregatorType AggregatorType { get; set; }

    /// <summary>
    /// Gets or sets whether the final node embedding is L2-normalised before the class head. Default: true.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Rescales every node's numbers to the same overall magnitude, so
    /// comparisons between nodes reflect direction rather than size.</para>
    /// </remarks>
    public bool Normalize { get; set; }

    /// <summary>
    /// Gets or sets the dropout rate. Default: 0.0, meaning no dropout.
    /// </summary>
    public double DropoutRate { get; set; }

    /// <summary>
    /// Gets or sets the width each layer computes for the node and for its neighbourhood. Default: 128. With
    /// <see cref="ConcatenateNeighbors"/> the embedding is twice as wide.
    /// </summary>
    [PaperDefault(128, Source = "williamleif/GraphSAGE supervised_train.py, --dim_1 and --dim_2")]
    public int HiddenSize { get; set; } = 128;

    /// <summary>
    /// Gets or sets whether a layer joins the node's part and the neighbourhood's part side by side (default) or adds
    /// them. <see cref="SAGEAggregatorType.Gcn"/> has one part only and gives the same width either way.
    /// </summary>
    public bool ConcatenateNeighbors { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the graph layers add a bias. Default: false. The class head always has one.
    /// </summary>
    public bool UseBias { get; set; } = false;

    /// <summary>
    /// Gets or sets the width of the layer that <see cref="SAGEAggregatorType.MaxPool"/> and
    /// <see cref="SAGEAggregatorType.MeanPool"/> apply to every neighbour. Default: 512.
    /// </summary>
    public int PoolingHiddenSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets the state width of the <see cref="SAGEAggregatorType.Lstm"/> aggregator. Default: 128.
    /// </summary>
    public int LstmHiddenSize { get; set; } = 128;

    /// <summary>
    /// Gets or sets whether the hidden layers are L2-normalised too, before their activation. Default: false.
    /// </summary>
    public bool NormalizeLayers { get; set; } = false;

    /// <summary>
    /// Gets or sets the learning rate of the default Adam optimizer. Default: 0.01.
    /// </summary>
    [PaperDefault(0.01, Source = "williamleif/GraphSAGE supervised_train.py, --learning_rate")]
    public double LearningRate { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the L2 penalty in the default optimizer. Default: 0.
    /// </summary>
    /// <remarks>
    /// As in the authors' program it covers the node and neighbour weights, their bias and the class head, but not the
    /// dense layer of the pooling aggregators or the LSTM; see <see cref="DecayInnerAggregatorWeights"/>.
    /// </remarks>
    [PaperDefault(0.0, Source = "williamleif/GraphSAGE supervised_train.py, --weight_decay")]
    public double WeightDecay { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets whether <see cref="WeightDecay"/> also covers the dense layer of the pooling aggregators and the
    /// LSTM. Default: false, as in the authors' program.
    /// </summary>
    public bool DecayInnerAggregatorWeights { get; set; } = false;

    /// <summary>
    /// Gets or sets the bound each gradient value is clamped to in the default optimizer; 0 turns it off. Default: 5.
    /// </summary>
    public double GradientClipValue { get; set; } = 5.0;

    /// <summary>
    /// Gets or sets how many neighbours mini-batch training samples per node, one entry per layer starting at the input
    /// layer. Default: 25 and 10. The last entry also serves any further layer.
    /// </summary>
    public int[] NeighborSampleSizes { get; set; } = [25, 10];

    /// <summary>Throws if a value this model requires has been left unset or is not positive.</summary>
    /// <exception cref="ArgumentException">Thrown when a required dimension is zero or negative.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(HiddenSize, nameof(HiddenSize));
        Require(PoolingHiddenSize, nameof(PoolingHiddenSize));
        Require(LstmHiddenSize, nameof(LstmHiddenSize));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        RequireNonNegative(GradientClipValue, nameof(GradientClipValue));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
        if (!Enum.IsDefined(typeof(SAGEAggregatorType), AggregatorType))
            throw new ArgumentException($"Unknown aggregator {AggregatorType}.", OptionsParameterName);
        if (NeighborSampleSizes is null || NeighborSampleSizes.Length == 0 || NeighborSampleSizes.Any(size => size <= 0))
        {
            throw new ArgumentException(
                $"{nameof(NeighborSampleSizes)} needs at least one entry, and every entry must be positive.", OptionsParameterName);
        }
    }
}
