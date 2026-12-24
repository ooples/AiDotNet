using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of TabM, an ensemble of small networks for tables that share most of their weights.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Gorishniy et al. 2024, "TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling". The defaults
/// are those of <c>TabM.make</c> and of the example in the authors' <c>tabm</c> package, which trains with batches of 256 rows and
/// stops when the validation score no longer improves.
/// </para>
/// <para>
/// <b>For Beginners:</b> The defaults work for most tables. Give the numeric columns a similar scale first; the authors turn
/// each into a normal distribution (<c>QuantileTransformer</c>) and scale a regression target to mean 0 and deviation 1. For
/// better predictions, try <see cref="NumberEmbedding"/> next.
/// </para>
/// </remarks>
public class TabMOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the authors' defaults.</summary>
    public TabMOptions()
    {
        // The authors' example clips the gradients to a norm of 1.
        MaxGradNorm = 1.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public TabMOptions(TabMOptions<T> other) : base(other)
    {
        NetworkArchitecture = other.NetworkArchitecture;
        NumEnsembleMembers = other.NumEnsembleMembers;
        NumLayers = other.NumLayers;
        HiddenDimension = other.HiddenDimension;
        DropoutRate = other.DropoutRate;
        Activation = other.Activation;
        StartScaling = other.StartScaling;
        NumberEmbedding = other.NumberEmbedding;
        NumberEmbeddingDimension = other.NumberEmbeddingDimension;
        NumFrequencies = other.NumFrequencies;
        FrequencyInitScale = other.FrequencyInitScale;
        NumBins = other.NumBins;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
    }

    /// <summary>Gets or sets how the members share their weights.</summary>
    /// <value>Defaults to <see cref="TabMArchitecture.BatchEnsemble"/>, the paper's TabM.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Keep the default. <see cref="TabMArchitecture.Mini"/> can train faster.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabMArchitecture.BatchEnsemble, Source = "TabM.make of the authors' tabm package")]
    public TabMArchitecture NetworkArchitecture { get; set; } = TabMArchitecture.BatchEnsemble;

    /// <summary>Gets or sets the number of networks in the ensemble.</summary>
    /// <value>Defaults to 32.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The prediction is the average over this many networks. 16 or 24 are faster and nearly as good.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(32, Source = "TabM.make of the authors' tabm package; the paper doesn't tune it")]
    public int NumEnsembleMembers { get; set; } = 32;

    /// <summary>Gets or sets the number of layers before the output layer.</summary>
    /// <value>Defaults to null, the authors' choice: 3, or 2 with a <see cref="NumberEmbedding"/>.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> More layers can learn more complicated rules and train more slowly. The paper tries 1 to 5.
    /// </para>
    /// </remarks>
    public int? NumLayers { get; set; }

    /// <summary>Gets or sets the number of values each layer returns.</summary>
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The width of the network. The paper tries 64 to 1024. Lower it for a small table.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(512, Source = "TabM.make of the authors' tabm package")]
    public int HiddenDimension { get; set; } = 512;

    /// <summary>Gets or sets the dropout after each layer.</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout hides a random share of the values during training, so the network can't learn the table by
    /// heart. 0 switches it off.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "TabM.make of the authors' tabm package")]
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the activation of the layers.</summary>
    /// <value>Defaults to ReLU.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> What lets the network learn more than straight lines. ReLU is a good choice.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(ActivationFunction.ReLU, Source = "TabM.make of the authors' tabm package")]
    public ActivationFunction Activation { get; set; } = ActivationFunction.ReLU;

    /// <summary>Gets or sets what the scales that make the members different start with.</summary>
    /// <value>
    /// Defaults to null, the authors' choice: random signs, or a normal distribution with a <see cref="NumberEmbedding"/>. Members
    /// that share nothing (<see cref="TabMArchitecture.Packed"/>) have no such scales.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Leave it unset.
    /// </para>
    /// </remarks>
    public TabMScalingInitialization? StartScaling { get; set; }

    /// <summary>Gets or sets what each numeric column is turned into first.</summary>
    /// <value>Defaults to <see cref="TabMNumberEmbedding.None"/>, as in <c>TabM.make</c>.</value>
    /// <remarks>
    /// <para>
    /// <see cref="TabMNumberEmbedding.PiecewiseLinear"/> takes its bins from the training table. When the network trains on
    /// batches without <c>AiModelBuilder</c>, it only sees the first batch; call <c>InitializeFrom</c> with more rows before.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The authors usually get better predictions with one of the embeddings.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabMNumberEmbedding.None, Source = "TabM.make of the authors' tabm package")]
    public TabMNumberEmbedding NumberEmbedding { get; set; } = TabMNumberEmbedding.None;

    /// <summary>Gets or sets the length of the vector a numeric column becomes.</summary>
    /// <value>
    /// Defaults to null, the authors' choice: 32 for <see cref="TabMNumberEmbedding.LinearReLU"/>, 24 for
    /// <see cref="TabMNumberEmbedding.Periodic"/> and 16 for <see cref="TabMNumberEmbedding.PiecewiseLinear"/>.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many numbers describe one number. It only matters with a <see cref="NumberEmbedding"/>.
    /// </para>
    /// </remarks>
    public int? NumberEmbeddingDimension { get; set; }

    /// <summary>Gets or sets the number of frequencies of a column with <see cref="TabMNumberEmbedding.Periodic"/>.</summary>
    /// <value>Defaults to 48.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The column goes through this many waves. More waves can follow finer patterns.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(48, Source = "PeriodicEmbeddings of the authors' rtdl_num_embeddings package")]
    public int NumFrequencies { get; set; } = 48;

    /// <summary>
    /// Gets or sets the deviation of the starting frequencies with <see cref="TabMNumberEmbedding.Periodic"/>.
    /// </summary>
    /// <value>Defaults to 0.01.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Larger values start with faster waves. This setting matters; the authors advise to try values from
    /// 0.01 to 100.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.01, Source = "PeriodicEmbeddings of the authors' rtdl_num_embeddings package")]
    public double FrequencyInitScale { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the most parts a column is split into with <see cref="TabMNumberEmbedding.PiecewiseLinear"/>.
    /// </summary>
    /// <value>Defaults to 48. The table needs more rows than that.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each part gets its own slope and about the same number of rows. The paper tries 2 to 128.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(48, Source = "compute_bins of the authors' rtdl_num_embeddings package")]
    public int NumBins { get; set; } = 48;

    /// <summary>Gets or sets the learning rate of the default optimizer, AdamW.</summary>
    /// <value>Defaults to 0.002.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the steps in which the network learns. If the loss jumps around, lower it. If the loss
    /// hardly falls, raise it.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2e-3, Source = "Default optimizer in the README of the authors' tabm package")]
    public double LearningRate { get; set; } = 2e-3;

    /// <summary>Gets or sets the weight decay of the default optimizer.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pulls all weights a little towards zero, which keeps the network simple. 0 switches it off.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(3e-4, Source = "Default optimizer in the README of the authors' tabm package")]
    public double WeightDecay { get; set; } = 3e-4;

    /// <summary>The number of layers in use.</summary>
    internal int ResolvedNumLayers => NumLayers ?? (NumberEmbedding == TabMNumberEmbedding.None ? 3 : 2);

    /// <summary>The starting scales in use.</summary>
    internal TabMScalingInitialization ResolvedStartScaling => StartScaling
        ?? (NumberEmbedding == TabMNumberEmbedding.None ? TabMScalingInitialization.RandomSigns : TabMScalingInitialization.Normal);

    /// <summary>The length of a number's vector in use.</summary>
    internal int ResolvedNumberEmbeddingDimension => NumberEmbeddingDimension ?? NumberEmbedding switch
    {
        TabMNumberEmbedding.LinearReLU => 32,
        TabMNumberEmbedding.Periodic => 24,
        _ => 16,
    };

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        RequireDefined(NetworkArchitecture, nameof(NetworkArchitecture));
        RequireDefined(Activation, nameof(Activation));
        RequireDefined(NumberEmbedding, nameof(NumberEmbedding));
        if (StartScaling is { } scaling)
        {
            RequireDefined(scaling, nameof(StartScaling));
            if (NetworkArchitecture == TabMArchitecture.Packed)
                throw new ArgumentException("StartScaling must be null for the packed architecture, whose members share nothing.");
        }
        Require(NumEnsembleMembers, nameof(NumEnsembleMembers));
        Require(ResolvedNumLayers, nameof(NumLayers));
        Require(HiddenDimension, nameof(HiddenDimension));
        RequireRate(DropoutRate, nameof(DropoutRate));
        Require(ResolvedNumberEmbeddingDimension, nameof(NumberEmbeddingDimension));
        Require(NumFrequencies, nameof(NumFrequencies));
        Require(FrequencyInitScale, nameof(FrequencyInitScale));
        if (NumBins < 2) throw new ArgumentException($"NumBins is {NumBins}, but a column needs at least 2 bins.");
        if (NumberEmbedding != TabMNumberEmbedding.None && columnCount == (CategoricalCardinalities?.Length ?? 0))
            throw new ArgumentException("NumberEmbedding needs numeric columns, but every column is categorical.");
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
    }

    private static void RequireDefined<TEnum>(TEnum value, string name) where TEnum : struct, Enum
    {
        if (!Enum.IsDefined(typeof(TEnum), value)) throw new ArgumentException($"{value} is not a known value of {name}.");
    }

    /// <summary>Creates a copy of the settings.</summary>
    /// <returns>A new instance with the same values.</returns>
    public TabMOptions<T> Clone() => new(this);
}
