using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings of the graph attention network. The defaults are those of the authors' program (PetarV-/GAT, execute_cora.py).
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The graph attention network lets each node decide which of its neighbours matter most, instead of
/// treating them all equally. The defaults reproduce the published model for the Cora citation graph.
/// </para>
/// </remarks>
public class GraphAttentionNetworkOptions : GraphEncoderOptions
{
    private const string Program = "PetarV-/GAT execute_cora.py, ";

    /// <summary>Initializes a new instance carrying the authors' defaults.</summary>
    public GraphAttentionNetworkOptions()
    {
        NumLayers = 2;
        MaxGradNorm = 0.0;
    }

    /// <summary>Initializes a new instance by copying another instance.</summary>
    /// <param name="other">The instance to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public GraphAttentionNetworkOptions(GraphAttentionNetworkOptions other)
    {
        if (other is null)
        {
            throw new ArgumentNullException(nameof(other));
        }

        Seed = other.Seed;
        NumLayers = other.NumLayers;
        CopyDirectionsFrom(other);
        MaxGradNorm = other.MaxGradNorm;
        NumHeads = other.NumHeads;
        NumOutputHeads = other.NumOutputHeads;
        HiddenSize = other.HiddenSize;
        DropoutRate = other.DropoutRate;
        FeatureDropoutRate = other.FeatureDropoutRate;
        AddSelfLoops = other.AddSelfLoops;
        LeakyReLUSlope = other.LeakyReLUSlope;
        UseAttentionBias = other.UseAttentionBias;
        UseResidual = other.UseResidual;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
    }

    /// <summary>
    /// Gets or sets the number of attention heads of every layer but the last. Their outputs are joined. Default: 8.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head forms its own opinion about which neighbours matter.</para>
    /// </remarks>
    [PaperDefault(8, Source = Program + "n_heads = [8, 1]")]
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of attention heads of the last layer. Their outputs are averaged. Default: 1; the paper uses 8
    /// for the Pubmed data.
    /// </summary>
    [PaperDefault(1, Source = Program + "n_heads = [8, 1]")]
    public int NumOutputHeads { get; set; } = 1;

    /// <summary>
    /// Gets or sets the width of each hidden layer after its heads are joined. Default: 64.
    /// </summary>
    /// <remarks>
    /// Each head computes HiddenSize / NumHeads features, 8 by default, so HiddenSize must be a multiple of NumHeads.
    /// </remarks>
    [PaperDefault(64, Source = Program + "hid_units = [8] for each of 8 heads")]
    public int HiddenSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the dropout on the attention coefficients during training: how often a node ignores a neighbour.
    /// Default: 0.6.
    /// </summary>
    [PaperDefault(0.6, Source = Program + "attn_drop: 0.6")]
    public double DropoutRate { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets the dropout on each head's input and on its projected features during training. Default: 0.6.
    /// </summary>
    [PaperDefault(0.6, Source = Program + "ffd_drop: 0.6")]
    public double FeatureDropoutRate { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets whether every node also attends to itself. Default: true.
    /// </summary>
    /// <remarks>Without it, a node without neighbours gets only the biases, and the residual connection if there is one.</remarks>
    [PaperDefault(true, Source = "PetarV-/GAT utils/process.py, adj_to_bias: adj + eye")]
    public bool AddSelfLoops { get; set; } = true;

    /// <summary>Gets or sets the slope of the LeakyReLU for negative attention scores. Default: 0.2.</summary>
    [PaperDefault(0.2, Source = "Velickovic et al. 2018, Sec. 2.1, and tf.nn.leaky_relu's default in utils/layers.py")]
    public double LeakyReLUSlope { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets whether each head adds two trained numbers to its attention scores. Default: true, as in the authors'
    /// program.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The paper's score of neighbour j for node i is LeakyReLU(a1 . W h_i + a2 . W h_j); set this to false for that formula.
    /// The authors' program computes LeakyReLU(a1 . W h_i + b1 + a2 . W h_j + b2). The numbers b1 and b2 start at 0, so both
    /// begin with the same coefficients and differ once training has changed them.
    /// </para>
    /// </remarks>
    [PaperDefault(true, Source = "PetarV-/GAT utils/layers.py, attn_head: conv1d(seq_fts, 1, 1) has a bias")]
    public bool UseAttentionBias { get; set; } = true;

    /// <summary>
    /// Gets or sets whether each head of the middle layers adds its input to its output. Default: false.
    /// </summary>
    /// <remarks>
    /// The first and the last layer never have a residual connection, so this needs at least 3 layers. When the widths differ,
    /// the input is projected with trained weights first.
    /// </remarks>
    [PaperDefault(false, Source = Program + "residual = False")]
    public bool UseResidual { get; set; }

    /// <summary>Gets or sets the learning rate of the Adam optimizer. Default: 0.005.</summary>
    [PaperDefault(0.005, Source = Program + "lr = 0.005")]
    public double LearningRate { get; set; } = 0.005;

    /// <summary>
    /// Gets or sets the L2 regularization strength on all weights and biases. Default: 0.0005; the paper uses 0.001 for Pubmed.
    /// </summary>
    /// <remarks>
    /// The authors add strength / 2 times the sum of the squared parameters to the loss. The loss that training reports does
    /// not include it.
    /// </remarks>
    [PaperDefault(0.0005, Source = Program + "l2_coef = 0.0005")]
    public double WeightDecay { get; set; } = 0.0005;

    /// <summary>Throws if a setting cannot be used.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of range or contradicts another.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(NumHeads, nameof(NumHeads));
        Require(NumOutputHeads, nameof(NumOutputHeads));
        Require(HiddenSize, nameof(HiddenSize));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
        RequireDecayCoefficient(FeatureDropoutRate, nameof(FeatureDropoutRate));
        if (double.IsNaN(LeakyReLUSlope) || double.IsInfinity(LeakyReLUSlope))
            throw new ArgumentException($"{nameof(LeakyReLUSlope)} must be a finite number.", OptionsParameterName);
        if (HiddenSize % NumHeads != 0)
        {
            throw new ArgumentException(
                $"HiddenSize ({HiddenSize}) must be a multiple of NumHeads ({NumHeads}); each head computes HiddenSize / NumHeads features.");
        }

        if (UseResidual && NumLayers < 3)
        {
            throw new ArgumentException(
                $"{nameof(UseResidual)} has no effect with {NumLayers} layers: the first and the last layer have no residual connection.",
                OptionsParameterName);
        }
    }
}
