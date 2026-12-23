using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of SAINT, a network for tables with attention between the columns of a row and between rows.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Somepalli et al. 2021, "SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive
/// Pre-Training", and the authors' code. Where the two differ, the setting says which one the default follows.
/// </para>
/// <para>
/// <b>For Beginners:</b> Scale numeric columns to mean 0 and deviation 1 first. A numeric cell without a value is NaN. A
/// categorical column with 3 categories uses the codes 0, 1 and 2, and 3 for a cell without a value.
/// </para>
/// </remarks>
public class SAINTOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public SAINTOptions()
    {
        // The paper and the authors' code don't clip gradients.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public SAINTOptions(SAINTOptions<T> other) : base(other)
    {
        Attention = other.Attention;
        EmbeddingDimension = other.EmbeddingDimension;
        NumHeads = other.NumHeads;
        NumLayers = other.NumLayers;
        HeadDimension = other.HeadDimension;
        RowHeadDimension = other.RowHeadDimension;
        FeedForwardMultiplier = other.FeedForwardMultiplier;
        FeedForwardActivation = other.FeedForwardActivation;
        UseProjectionBias = other.UseProjectionBias;
        AddNormalizedInput = other.AddNormalizedInput;
        AttentionDropoutRate = other.AttentionDropoutRate;
        FeedForwardDropoutRate = other.FeedForwardDropoutRate;
        ResidualDropoutRate = other.ResidualDropoutRate;
        LayerNormEpsilon = other.LayerNormEpsilon;
        NumericalHiddenDimension = other.NumericalHiddenDimension;
        EmbeddingInitScale = other.EmbeddingInitScale;
        OutputHiddenDimension = other.OutputHiddenDimension;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        PretrainingEpochs = other.PretrainingEpochs;
        PretrainingBatchSize = other.PretrainingBatchSize;
        PretrainingReplacementRate = other.PretrainingReplacementRate;
        PretrainingMixupWeight = other.PretrainingMixupWeight;
        PretrainingTemperature = other.PretrainingTemperature;
        PretrainingProjection = other.PretrainingProjection;
        PretrainingContrastiveWeight = other.PretrainingContrastiveWeight;
        PretrainingCategoryWeight = other.PretrainingCategoryWeight;
        PretrainingNumberWeight = other.PretrainingNumberWeight;
    }

    /// <summary>Gets or sets what the cells of the table look at.</summary>
    /// <value><see cref="TabularAttention.ColumnsAndRows"/> by default. With <see cref="TabularAttention.Columns"/> each row is predicted on its own.</value>
    [AiDotNet.Attributes.PaperDefault(TabularAttention.ColumnsAndRows, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public TabularAttention Attention { get; set; } = TabularAttention.ColumnsAndRows;

    /// <summary>Gets or sets the length of the vector that stands for a cell.</summary>
    /// <value>The width, 32 by default. The paper uses 8 or less for tables with very many columns.</value>
    [AiDotNet.Attributes.PaperDefault(32, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public int EmbeddingDimension { get; set; } = 32;

    /// <summary>Gets or sets the number of attention heads.</summary>
    /// <value>The heads, 8 by default. The authors' code takes 4 as soon as rows look at each other.</value>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public int NumHeads { get; set; } = 8;

    /// <summary>Gets or sets the number of stages.</summary>
    /// <value>The stages, or null (the default) for 6 with attention between columns only and 1 otherwise, as in the authors' code.</value>
    public int? NumLayers { get; set; }

    /// <summary>Gets or sets the width of each head of the attention between columns.</summary>
    /// <value>16 by default.</value>
    [AiDotNet.Attributes.PaperDefault(16, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public int HeadDimension { get; set; } = 16;

    /// <summary>Gets or sets the width of each head of the attention between rows.</summary>
    /// <value>64 by default.</value>
    [AiDotNet.Attributes.PaperDefault(64, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public int RowHeadDimension { get; set; } = 64;

    /// <summary>Gets or sets the width of the feed-forward parts as a multiple of what they refine.</summary>
    /// <value>The multiple, 4 by default.</value>
    public double FeedForwardMultiplier { get; set; } = 4.0;

    /// <summary>Gets or sets the activation of the feed-forward parts.</summary>
    /// <value>GEGLU by default, as in the authors' code. The paper writes GELU.</value>
    public TabularFeedForwardActivation FeedForwardActivation { get; set; } = TabularFeedForwardActivation.GEGLU;

    /// <summary>Gets or sets whether the query, key and value projections have a bias.</summary>
    /// <value>False by default.</value>
    public bool UseProjectionBias { get; set; }

    /// <summary>Gets or sets whether each part of a block is added to its normalized input instead of the input itself.</summary>
    /// <value>True by default, as in the authors' code.</value>
    public bool AddNormalizedInput { get; set; } = true;

    /// <summary>Gets or sets the dropout on the attention weights.</summary>
    /// <value>0.1 by default, the paper's value. The authors' code declares it but never applies it; set 0 to match that.</value>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double AttentionDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the dropout after the feed-forward activation.</summary>
    /// <value>The rate, or null (the default) for 0.1 with attention between columns only and 0.8 otherwise, as in the paper.</value>
    public double? FeedForwardDropoutRate { get; set; }

    /// <summary>Gets or sets the dropout on what each part of a block adds to its input.</summary>
    /// <value>0 by default.</value>
    public double ResidualDropoutRate { get; set; }

    /// <summary>Gets or sets the epsilon of the layer norms.</summary>
    /// <value>1e-5 by default.</value>
    public double LayerNormEpsilon { get; set; } = 1e-5;

    /// <summary>Gets or sets the hidden width of the small network that turns a number into a vector.</summary>
    /// <value>100 by default. Each numeric column has a network of its own.</value>
    public int NumericalHiddenDimension { get; set; } = 100;

    /// <summary>Gets or sets the standard deviation of the initial vectors of categories and missing values.</summary>
    /// <value>1 by default.</value>
    public double EmbeddingInitScale { get; set; } = 1.0;

    /// <summary>Gets or sets the width of the hidden layer of the head.</summary>
    /// <value>1000 by default.</value>
    public int OutputHiddenDimension { get; set; } = 1000;

    /// <summary>Gets or sets the learning rate.</summary>
    /// <value>1e-4 by default.</value>
    [AiDotNet.Attributes.PaperDefault(1e-4, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the weight decay of AdamW.</summary>
    /// <value>0.01 by default.</value>
    [AiDotNet.Attributes.PaperDefault(0.01, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets how often pre-training goes through the rows.</summary>
    /// <value>50 by default.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(50, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public int PretrainingEpochs { get; set; } = 50;

    /// <summary>Gets or sets the number of rows in one pre-training step.</summary>
    /// <value>256 by default. The contrastive part compares each row with the others of its batch, so more rows make it harder.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(256, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public int PretrainingBatchSize { get; set; } = 256;

    /// <summary>Gets or sets the share of cells that pre-training replaces with the same column of another row (CutMix).</summary>
    /// <value>0.3 by default.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double PretrainingReplacementRate { get; set; } = 0.3;

    /// <summary>Gets or sets the weight of a row in its mixture with another row (mixup). The other row gets the rest.</summary>
    /// <value>0.2 by default. 1 mixes nothing.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(0.2, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double PretrainingMixupWeight { get; set; } = 0.2;

    /// <summary>Gets or sets what the similarities of the contrastive loss are divided by.</summary>
    /// <value>0.7 by default.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(0.7, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double PretrainingTemperature { get; set; } = 0.7;

    /// <summary>Gets or sets the projections of the two views in the contrastive loss.</summary>
    /// <value><see cref="ContrastiveProjection.Separate"/> by default.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    public ContrastiveProjection PretrainingProjection { get; set; } = ContrastiveProjection.Separate;

    /// <summary>Gets or sets the weight of the contrastive loss.</summary>
    /// <value>0.5 by default, as in the authors' code. 0 leaves it out.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double PretrainingContrastiveWeight { get; set; } = 0.5;

    /// <summary>Gets or sets the weight of recovering the original categories.</summary>
    /// <value>1 by default, as in the authors' code. 0 leaves it out.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double PretrainingCategoryWeight { get; set; } = 1.0;

    /// <summary>Gets or sets the weight of recovering the original numbers.</summary>
    /// <value>10 by default, as in the paper and the authors' code. 0 leaves it out.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains with answers; this setting belongs to SAINTNetwork.Pretrain, which SAINTNetworkPaperTests covers.")]
    [AiDotNet.Attributes.PaperDefault(10.0, Source = "Somepalli et al. 2021, Sec. 4 and the authors' training script")]
    public double PretrainingNumberWeight { get; set; } = 10.0;

    internal int EffectiveNumLayers => NumLayers ?? (Attention == TabularAttention.Columns ? 6 : 1);

    internal double EffectiveFeedForwardDropoutRate => FeedForwardDropoutRate ?? (Attention == TabularAttention.Columns ? 0.1 : 0.8);

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        Require(EmbeddingDimension, nameof(EmbeddingDimension));
        Require(NumHeads, nameof(NumHeads));
        Require(EffectiveNumLayers, nameof(NumLayers));
        Require(HeadDimension, nameof(HeadDimension));
        Require(RowHeadDimension, nameof(RowHeadDimension));
        Require(FeedForwardMultiplier, nameof(FeedForwardMultiplier));
        Require((int)(EmbeddingDimension * FeedForwardMultiplier), nameof(FeedForwardMultiplier));
        RequireRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireRate(EffectiveFeedForwardDropoutRate, nameof(FeedForwardDropoutRate));
        RequireRate(ResidualDropoutRate, nameof(ResidualDropoutRate));
        Require(LayerNormEpsilon, nameof(LayerNormEpsilon));
        Require(NumericalHiddenDimension, nameof(NumericalHiddenDimension));
        Require(EmbeddingInitScale, nameof(EmbeddingInitScale));
        Require(OutputHiddenDimension, nameof(OutputHiddenDimension));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        Require(PretrainingEpochs, nameof(PretrainingEpochs));
        Require(PretrainingBatchSize, nameof(PretrainingBatchSize));
        if (!(PretrainingReplacementRate >= 0 && PretrainingReplacementRate <= 1))
            throw new ArgumentException($"PretrainingReplacementRate is {PretrainingReplacementRate}, but it must be from 0 to 1.");
        if (!(PretrainingMixupWeight > 0 && PretrainingMixupWeight <= 1))
            throw new ArgumentException($"PretrainingMixupWeight is {PretrainingMixupWeight}, but it must be above 0 and at most 1.");
        Require(PretrainingTemperature, nameof(PretrainingTemperature));
        RequireNonNegative(PretrainingContrastiveWeight, nameof(PretrainingContrastiveWeight));
        RequireNonNegative(PretrainingCategoryWeight, nameof(PretrainingCategoryWeight));
        RequireNonNegative(PretrainingNumberWeight, nameof(PretrainingNumberWeight));
    }

    /// <summary>Creates a copy of these settings.</summary>
    /// <returns>The copy.</returns>
    public SAINTOptions<T> Clone() => new(this);
}
