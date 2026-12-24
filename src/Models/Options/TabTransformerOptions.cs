using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of TabTransformer, a network for tables whose categorical columns pass through a transformer.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Huang et al. 2020, "TabTransformer: Tabular Data Modeling Using Contextual Embeddings". The defaults are the
/// paper's where it gives a value: width 32, 6 blocks, 8 heads, a column part of an eighth of the width, and a head with
/// hidden layers of 4 and 2 times its input. The authors published no code. They searched the learning rate (1e-6 to 1e-3),
/// the weight decay (1e-6 to 1e-1) and the dropout (0 to 0.5) for each table, so tune those three for yours.
/// </para>
/// <para>
/// For the well-known variant of the <c>tab-transformer-pytorch</c> package set <see cref="UsePreLayerNorm"/>,
/// <see cref="FeedForwardActivation"/> to GEGLU, <see cref="HeadDimension"/> to 16, <see cref="UseProjectionBias"/> and
/// <see cref="UseHeadBatchNorm"/> to false, and <see cref="HeadActivation"/> to ReLU.
/// </para>
/// <para>
/// <b>For Beginners:</b> Name your categorical columns in <see cref="TabularNetworkOptions.CategoricalColumns"/> and
/// <see cref="TabularNetworkOptions.CategoricalCardinalities"/>. Without them the transformer has nothing to do and only the
/// head is left.
/// </para>
/// </remarks>
public class TabTransformerOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the paper's defaults.</summary>
    public TabTransformerOptions()
    {
        // The paper doesn't mention gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public TabTransformerOptions(TabTransformerOptions<T> other) : base(other)
    {
        EmbeddingDimension = other.EmbeddingDimension;
        NumHeads = other.NumHeads;
        HeadDimension = other.HeadDimension;
        NumLayers = other.NumLayers;
        FeedForwardMultiplier = other.FeedForwardMultiplier;
        FeedForwardActivation = other.FeedForwardActivation;
        UsePreLayerNorm = other.UsePreLayerNorm;
        UseProjectionBias = other.UseProjectionBias;
        LayerNormEpsilon = other.LayerNormEpsilon;
        AttentionDropoutRate = other.AttentionDropoutRate;
        FeedForwardDropoutRate = other.FeedForwardDropoutRate;
        ResidualDropoutRate = other.ResidualDropoutRate;
        ColumnEmbedding = other.ColumnEmbedding;
        ColumnEmbeddingDivisor = other.ColumnEmbeddingDivisor;
        EmbeddingInitScale = other.EmbeddingInitScale;
        ColumnEmbeddingInitScale = other.ColumnEmbeddingInitScale;
        AddMissingCategory = other.AddMissingCategory;
        NormalizeNumericalColumns = other.NormalizeNumericalColumns;
        HeadMultipliers = other.HeadMultipliers.ToArray();
        HeadActivation = other.HeadActivation;
        UseHeadBatchNorm = other.UseHeadBatchNorm;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        PretrainingMethod = other.PretrainingMethod;
        PretrainingReplacementRate = other.PretrainingReplacementRate;
        PretrainingEpochs = other.PretrainingEpochs;
        PretrainingBatchSize = other.PretrainingBatchSize;
    }

    /// <summary>Gets or sets the length of the vector that stands for a category.</summary>
    /// <value>The width, 32 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The network describes every category by this many learned numbers. More numbers can hold
    /// finer differences, but small tables are memorized more easily.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(32, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public int EmbeddingDimension { get; set; } = 32;

    /// <summary>Gets or sets the number of attention heads.</summary>
    /// <value>The heads, 8 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A head is one way of deciding which cells matter to each other. Several heads look at
    /// the same row in different ways and the results are joined.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public int NumHeads { get; set; } = 8;

    /// <summary>Gets or sets the width of each head.</summary>
    /// <value>The width, or null (the default) for <see cref="EmbeddingDimension"/> divided by <see cref="NumHeads"/>.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many numbers a head uses to compare two columns. Leave it unset to split the vector
    /// evenly between the heads.
    /// </para>
    /// </remarks>
    public int? HeadDimension { get; set; }

    /// <summary>Gets or sets the number of transformer blocks.</summary>
    /// <value>The blocks, 6 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In each block the categorical columns look at each other once more. More blocks can find
    /// more involved patterns and take longer to train.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(6, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public int NumLayers { get; set; } = 6;

    /// <summary>Gets or sets the width of the feed-forward part as a multiple of <see cref="EmbeddingDimension"/>.</summary>
    /// <value>The multiple, 4 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After looking at the other cells, each cell goes through a small network. With a
    /// multiple of 4 its hidden layer is four times as wide as its input.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(4.0, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public double FeedForwardMultiplier { get; set; } = 4.0;

    /// <summary>Gets the width of the feed-forward part after its activation.</summary>
    public int FeedForwardDimension => (int)(EmbeddingDimension * FeedForwardMultiplier);

    /// <summary>Gets or sets the activation of the feed-forward part.</summary>
    /// <value>ReLU by default, that of the transformer the paper builds on (Vaswani et al. 2017).</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The activation lets the network learn curves instead of straight lines only. Keep the
    /// default unless you compare variants.
    /// </para>
    /// </remarks>
    public TabularFeedForwardActivation FeedForwardActivation { get; set; } = TabularFeedForwardActivation.ReLU;

    /// <summary>Gets or sets whether each part of a block normalizes what it reads instead of its sum with the input.</summary>
    /// <value>False by default: the paper normalizes after each part.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Normalizing keeps the numbers inside the network at a similar size. Doing it first often
    /// makes deep networks easier to train; the paper does it last.
    /// </para>
    /// </remarks>
    public bool UsePreLayerNorm { get; set; }

    /// <summary>Gets or sets whether the query, key and value projections have a bias.</summary>
    /// <value>True by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A bias is a learned constant that is added to a result. It rarely changes the quality
    /// much.
    /// </para>
    /// </remarks>
    public bool UseProjectionBias { get; set; } = true;

    /// <summary>Gets or sets the epsilon of the layer norms.</summary>
    /// <value>1e-5 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A tiny number that prevents a division by zero. There is almost never a reason to change
    /// it.
    /// </para>
    /// </remarks>
    public double LayerNormEpsilon { get; set; } = 1e-5;

    /// <summary>Gets or sets the dropout on the attention weights.</summary>
    /// <value>0.1 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout ignores random parts during training, so the network can't rely on a single one.
    /// A rate of 0.1 ignores one connection between cells in ten. Raise it if new rows are predicted much worse than
    /// the training rows.
    /// </para>
    /// </remarks>
    public double AttentionDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the dropout after the feed-forward activation.</summary>
    /// <value>0.1 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training this share of the hidden numbers is ignored at random, so the network
    /// can't rely on a single one. Raise it if new rows are predicted much worse than the training rows.
    /// </para>
    /// </remarks>
    public double FeedForwardDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the dropout on what each part of a block adds to its input.</summary>
    /// <value>0.1 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This ignores a random share of what each part adds. Raise it if new rows are predicted
    /// much worse than the training rows, and use 0 to switch it off.
    /// </para>
    /// </remarks>
    public double ResidualDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets how a category's vector shows which column it belongs to.</summary>
    /// <value><see cref="TabularColumnEmbedding.Concatenate"/> by default, as in the paper.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The code 1 can mean "red" in one column and "large" in another. This setting decides how
    /// the network is told which column a code comes from.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabularColumnEmbedding.Concatenate, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public TabularColumnEmbedding ColumnEmbedding { get; set; } = TabularColumnEmbedding.Concatenate;

    /// <summary>
    /// Gets or sets which part of <see cref="EmbeddingDimension"/> is shared by a whole column with
    /// <see cref="TabularColumnEmbedding.Concatenate"/>.
    /// </summary>
    /// <value>8 by default: one eighth.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With a width of 32 and a value of 8, every category has 28 numbers of its own and shares
    /// 4 with the other categories of its column.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public int ColumnEmbeddingDivisor { get; set; } = 8;

    /// <summary>Gets or sets the standard deviation of the initial category vectors.</summary>
    /// <value>1 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The vectors start as random numbers and are then learned. This is how far those first
    /// numbers spread around 0.
    /// </para>
    /// </remarks>
    public double EmbeddingInitScale { get; set; } = 1.0;

    /// <summary>Gets or sets the standard deviation of the initial column vectors.</summary>
    /// <value>0.02 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The numbers that mark a column start at random and are then learned. This is how far
    /// those first numbers spread around 0.
    /// </para>
    /// </remarks>
    public double ColumnEmbeddingInitScale { get; set; } = 0.02;

    /// <summary>Gets or sets whether every categorical column has an extra category for missing values.</summary>
    /// <value>True by default, as in the paper.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A column with 3 categories uses the codes 0, 1 and 2. With this setting the code 3 stands for
    /// "missing", so you don't have to fill in a value you don't know.
    /// </para>
    /// </remarks>
    public bool AddMissingCategory { get; set; } = true;

    /// <summary>Gets or sets whether the numeric columns of a row are layer-normalized together.</summary>
    /// <value>True by default. A single numeric column is never normalized, because that would erase it.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This brings the numbers of a row to a common scale, so a large one, such as an income,
    /// doesn't drown out a small one, such as an age.
    /// </para>
    /// </remarks>
    public bool NormalizeNumericalColumns { get; set; } = true;

    /// <summary>Gets or sets the widths of the head's hidden layers as multiples of its input.</summary>
    /// <value>4 and 2 by default.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The head turns the row into the prediction. With 4 and 2 it has two hidden layers, four
    /// times and twice as wide as its input. An empty list gives a head without hidden layers.
    /// </para>
    /// </remarks>
    public int[] HeadMultipliers { get; set; } = { 4, 2 };

    /// <summary>Gets or sets the activation of the head's hidden layers.</summary>
    /// <value>SELU by default, which the paper gives for its MLPs.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The activation lets the head learn curves instead of straight lines only. Keep the
    /// default unless you compare variants.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(ActivationFunction.SELU, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public ActivationFunction HeadActivation { get; set; } = ActivationFunction.SELU;

    /// <summary>Gets or sets whether a batch norm follows each hidden layer of the head.</summary>
    /// <value>True by default, which the paper gives for its MLPs.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Batch norm keeps the numbers of a layer at a similar size by comparing the rows of a
    /// batch. Train with more than a few rows per batch when it is on.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public bool UseHeadBatchNorm { get; set; } = true;

    /// <summary>Gets or sets the learning rate.</summary>
    /// <value>1e-4 by default. The paper searches from 1e-6 to 1e-3 for each table.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the steps in which the network learns. If the loss jumps around, lower it.
    /// If the loss hardly falls, raise it.
    /// </para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the weight decay of AdamW.</summary>
    /// <value>1e-5 by default. The paper searches from 1e-6 to 1e-1 for each table.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This pulls all weights slightly towards 0 in every step, which keeps the network from
    /// memorizing the training rows. 0 switches it off.
    /// </para>
    /// </remarks>
    public double WeightDecay { get; set; } = 1e-5;

    /// <summary>Gets or sets what the network learns when it is pre-trained on rows without answers.</summary>
    /// <value><see cref="TabularPretrainingMethod.ReplacedTokenDetection"/> by default, which the paper uses in its own comparisons.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pre-training learns from rows without answers. The network either has to notice which
    /// cells were swapped, or has to guess cells that were hidden.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabularPretrainingMethod.ReplacedTokenDetection, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public TabularPretrainingMethod PretrainingMethod { get; set; } = TabularPretrainingMethod.ReplacedTokenDetection;

    /// <summary>Gets or sets the share of a row's categorical cells that pre-training replaces or masks.</summary>
    /// <value>0.3 by default, as in the paper. At least one cell of each row is chosen.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With 0.3, about three categorical cells in ten are changed, and the network learns by
    /// finding or restoring them.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "Huang et al. 2020, Secs. 2 and 3 and appendix B")]
    public double PretrainingReplacementRate { get; set; } = 0.3;

    /// <summary>Gets or sets how often pre-training goes through the rows.</summary>
    /// <value>10 by default. The paper gives no number.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pre-training learns from rows without answers before the real training. One epoch is one
    /// pass over those rows.
    /// </para>
    /// </remarks>
    public int PretrainingEpochs { get; set; } = 10;

    /// <summary>Gets or sets the number of rows in one pre-training step.</summary>
    /// <value>256 by default. The paper gives no number.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The network looks at this many rows before it changes its weights. More rows give
    /// steadier steps and need more memory.
    /// </para>
    /// </remarks>
    public int PretrainingBatchSize { get; set; } = 256;

    /// <summary>The number of vectors of each categorical column, with the one for missing values, or null for none.</summary>
    internal int[]? TableCardinalities
        => CategoricalCardinalities?.Select(count => AddMissingCategory ? checked(count + 1) : count).ToArray();

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        Require(EmbeddingDimension, nameof(EmbeddingDimension));
        Require(NumHeads, nameof(NumHeads));
        Require(NumLayers, nameof(NumLayers));
        if (HeadDimension is int width) Require(width, nameof(HeadDimension));
        else if (EmbeddingDimension % NumHeads != 0)
            throw new ArgumentException(
                $"EmbeddingDimension ({EmbeddingDimension}) must be divisible by NumHeads ({NumHeads}), or set HeadDimension.");
        Require(FeedForwardMultiplier, nameof(FeedForwardMultiplier));
        Require(FeedForwardDimension, nameof(FeedForwardDimension));
        Require(LayerNormEpsilon, nameof(LayerNormEpsilon));
        RequireRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireRate(FeedForwardDropoutRate, nameof(FeedForwardDropoutRate));
        RequireRate(ResidualDropoutRate, nameof(ResidualDropoutRate));
        if (ColumnEmbedding == TabularColumnEmbedding.Concatenate
            && (ColumnEmbeddingDivisor < 2 || EmbeddingDimension / ColumnEmbeddingDivisor < 1))
            throw new ArgumentException(
                $"ColumnEmbeddingDivisor is {ColumnEmbeddingDivisor}, but it must be from 2 to EmbeddingDimension ({EmbeddingDimension}).");
        Require(EmbeddingInitScale, nameof(EmbeddingInitScale));
        Require(ColumnEmbeddingInitScale, nameof(ColumnEmbeddingInitScale));
        if (HeadMultipliers is null) throw new ArgumentException("HeadMultipliers is null. Use an empty array for no hidden layer.");
        foreach (int multiplier in HeadMultipliers) Require(multiplier, nameof(HeadMultipliers));
        if (HeadActivation == ActivationFunction.Softmax)
            throw new ArgumentException("HeadActivation can't be Softmax: it needs a function of one value.");
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        if (!(PretrainingReplacementRate > 0 && PretrainingReplacementRate <= 1))
            throw new ArgumentException($"PretrainingReplacementRate is {PretrainingReplacementRate}, but it must be above 0 and at most 1.");
        Require(PretrainingEpochs, nameof(PretrainingEpochs));
        Require(PretrainingBatchSize, nameof(PretrainingBatchSize));
    }

    /// <summary>Creates a copy of these settings.</summary>
    /// <returns>The copy.</returns>
    public TabTransformerOptions<T> Clone() => new(this);
}
