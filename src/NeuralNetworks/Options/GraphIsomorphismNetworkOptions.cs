using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="GraphIsomorphismNetwork{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// The defaults are those of the authors' program, github.com/weihua916/powerful-gnns (main.py).
/// </para>
/// <para>
/// <b>For Beginners:</b> A graph isomorphism network adds up the features of each node's neighbours, which lets it tell apart
/// graphs that averaging networks confuse. By default it returns one prediction per graph, such as whether a molecule is
/// toxic. Set <see cref="GraphPooling"/> to null to get one prediction per node.
/// </para>
/// </remarks>
public class GraphIsomorphismNetworkOptions : GraphEncoderOptions
{
    private const string Program = "weihua916/powerful-gnns main.py, ";

    /// <summary>Initializes a new instance carrying the authors' defaults.</summary>
    public GraphIsomorphismNetworkOptions()
    {
        NumLayers = 5;
        MaxGradNorm = 0.0;
    }

    /// <summary>Initializes a new instance by copying another instance.</summary>
    /// <param name="other">The instance to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public GraphIsomorphismNetworkOptions(GraphIsomorphismNetworkOptions other)
    {
        if (other is null)
        {
            throw new ArgumentNullException(nameof(other));
        }

        Seed = other.Seed;
        NumLayers = other.NumLayers;
        CopyDirectionsFrom(other);
        MaxGradNorm = other.MaxGradNorm;
        HiddenSize = other.HiddenSize;
        MlpHiddenDim = other.MlpHiddenDim;
        NumMlpLayers = other.NumMlpLayers;
        LearnEpsilon = other.LearnEpsilon;
        InitialEpsilon = other.InitialEpsilon;
        FinalDropoutRate = other.FinalDropoutRate;
        GraphPooling = other.GraphPooling;
        NeighborPooling = other.NeighborPooling;
        UseBatchNormalization = other.UseBatchNormalization;
        LearningRate = other.LearningRate;
        LearningRateDecaySteps = other.LearningRateDecaySteps;
        LearningRateDecayFactor = other.LearningRateDecayFactor;
        BatchSize = other.BatchSize;
    }

    /// <summary>
    /// Gets or sets the width of every hidden representation. Default: 64.
    /// </summary>
    [PaperDefault(64, Source = Program + "--hidden_dim")]
    public int HiddenSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the hidden width inside each layer's small network. Default: null, which uses
    /// <see cref="HiddenSize"/> as the authors do.
    /// </summary>
    public int? MlpHiddenDim { get; set; }

    /// <summary>
    /// Gets or sets how many linear maps each layer's small network has. Default: 2; 1 makes it a linear map.
    /// </summary>
    [PaperDefault(2, Source = Program + "--num_mlp_layers")]
    public int NumMlpLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets whether the weight of a node's own features, 1 + epsilon, is trained. Default: false.
    /// </summary>
    /// <remarks>
    /// Without it a node counts as one of its own neighbours, also when they are averaged or reduced to their maximum.
    /// </remarks>
    [PaperDefault(false, Source = Program + "--learn_eps")]
    public bool LearnEpsilon { get; set; }

    /// <summary>
    /// Gets or sets the value epsilon starts at, or keeps when it is not trained. Default: 0.
    /// </summary>
    [PaperDefault(0.0, Source = "weihua916/powerful-gnns models/graphcnn.py, self.eps")]
    public double InitialEpsilon { get; set; }

    /// <summary>
    /// Gets or sets the dropout rate on the scores each layer contributes. Default: 0.5.
    /// </summary>
    [PaperDefault(0.5, Source = Program + "--final_dropout")]
    public double FinalDropoutRate { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets how the nodes of a graph become one prediction: Sum, Mean or Max. Null returns one prediction per node.
    /// Default: Sum.
    /// </summary>
    [PaperDefault(AiDotNet.Enums.GraphPooling.Sum, Source = Program + "--graph_pooling_type")]
    public GraphPooling? GraphPooling { get; set; } = AiDotNet.Enums.GraphPooling.Sum;

    /// <summary>
    /// Gets or sets how a node's neighbours are combined: Sum, Mean or Max. Default: Sum.
    /// </summary>
    [PaperDefault(AiDotNet.Enums.GraphPooling.Sum, Source = Program + "--neighbor_pooling_type")]
    public GraphPooling NeighborPooling { get; set; } = AiDotNet.Enums.GraphPooling.Sum;

    /// <summary>
    /// Gets or sets whether batch normalization follows every linear map but the last of a layer, and every layer.
    /// Default: true.
    /// </summary>
    [PaperDefault(true, Source = "weihua916/powerful-gnns models/graphcnn.py and mlp.py, BatchNorm1d")]
    public bool UseBatchNormalization { get; set; } = true;

    /// <summary>
    /// Gets or sets the learning rate of the default Adam optimizer. Default: 0.01.
    /// </summary>
    [PaperDefault(0.01, Source = Program + "--lr")]
    public double LearningRate { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets after how many epochs the learning rate is lowered, again and again. Default: 50.
    /// </summary>
    [PaperDefault(50, Source = Program + "StepLR(step_size=50)")]
    public int LearningRateDecaySteps { get; set; } = 50;

    /// <summary>
    /// Gets or sets the factor the learning rate is multiplied by each time. Default: 0.5; 1 keeps it constant.
    /// </summary>
    [PaperDefault(0.5, Source = Program + "StepLR(gamma=0.5)")]
    public double LearningRateDecayFactor { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets how many graphs a training step uses. Default: 32.
    /// </summary>
    [PaperDefault(32, Source = Program + "--batch_size")]
    public int BatchSize { get; set; } = 32;

    /// <summary>The hidden width inside each layer's small network that is in use.</summary>
    internal int MlpWidth => MlpHiddenDim ?? HiddenSize;

    /// <summary>Checks the values.</summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(HiddenSize, nameof(HiddenSize));
        Require(MlpWidth, nameof(MlpHiddenDim));
        Require(NumMlpLayers, nameof(NumMlpLayers));
        Require(LearningRate, nameof(LearningRate));
        Require(LearningRateDecaySteps, nameof(LearningRateDecaySteps));
        Require(LearningRateDecayFactor, nameof(LearningRateDecayFactor));
        Require(BatchSize, nameof(BatchSize));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));
        RequireDecayCoefficient(FinalDropoutRate, nameof(FinalDropoutRate));
        if (double.IsNaN(InitialEpsilon) || double.IsInfinity(InitialEpsilon))
            throw new ArgumentException($"{nameof(InitialEpsilon)} must be a finite number.", OptionsParameterName);
        RequirePooling(NeighborPooling, nameof(NeighborPooling));
        if (GraphPooling is { } pooling) RequirePooling(pooling, nameof(GraphPooling));
    }

    private static void RequirePooling(GraphPooling pooling, string name)
    {
        if (pooling is not (AiDotNet.Enums.GraphPooling.Sum or AiDotNet.Enums.GraphPooling.Mean or AiDotNet.Enums.GraphPooling.Max))
            throw new ArgumentException($"{name} must be Sum, Mean or Max; {pooling} is not supported.", OptionsParameterName);
    }
}
