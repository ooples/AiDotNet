using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of the FT-Transformer, a transformer that treats every column of a table as a token.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Gorishniy et al. 2021, "Revisiting Deep Learning Models for Tabular Data". The defaults are those of the
/// authors' <c>rtdl_revisiting_models</c> package for its three-block model.
/// </para>
/// <para>
/// <b>For Beginners:</b> Each column becomes a vector, and attention lets the columns look at each other. The defaults work
/// for most tables. For a larger or smaller model the authors change these together:
/// <list type="table">
/// <listheader><term>NumLayers</term><description>EmbeddingDimension, AttentionDropoutRate, FeedForwardDropoutRate</description></listheader>
/// <item><term>1</term><description>96, 0.1, 0.0</description></item>
/// <item><term>2</term><description>128, 0.15, 0.05</description></item>
/// <item><term>3</term><description>192, 0.2, 0.1</description></item>
/// <item><term>4</term><description>256, 0.25, 0.15</description></item>
/// <item><term>5</term><description>320, 0.3, 0.2</description></item>
/// <item><term>6</term><description>384, 0.35, 0.25</description></item>
/// </list>
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Gorishniy et al. 2021 (FT-Transformer): authors' recipe does not apply global gradient norm clipping")]
public class FTTransformerOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the authors' defaults.</summary>
    public FTTransformerOptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public FTTransformerOptions(FTTransformerOptions<T> other) : base(other)
    {
        EmbeddingDimension = other.EmbeddingDimension;
        NumHeads = other.NumHeads;
        NumLayers = other.NumLayers;
        FeedForwardMultiplier = other.FeedForwardMultiplier;
        FeedForwardActivation = other.FeedForwardActivation;
        AttentionDropoutRate = other.AttentionDropoutRate;
        FeedForwardDropoutRate = other.FeedForwardDropoutRate;
        ResidualDropoutRate = other.ResidualDropoutRate;
        UsePreLayerNorm = other.UsePreLayerNorm;
        LayerNormEpsilon = other.LayerNormEpsilon;
        EmbeddingInitScale = other.EmbeddingInitScale;
        UseNumericalBias = other.UseNumericalBias;
        UseCategoricalBias = other.UseCategoricalBias;
        KeyValueCompressionRatio = other.KeyValueCompressionRatio;
        ShareKeyValueCompression = other.ShareKeyValueCompression;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
    }

    /// <summary>Gets or sets the width of a column's token; a multiple of <see cref="NumHeads"/>.</summary>
    /// <value>Defaults to 192.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The transformer represents each column by this many numbers. The default width
    /// splits evenly across eight heads, giving 24 numbers per head.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(192, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public int EmbeddingDimension { get; set; } = 192;

    /// <summary>Gets or sets the number of attention heads, each of which can follow a different relation between columns.</summary>
    /// <value>Defaults to 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head looks for its own relationships among the columns. Increasing the
    /// head count splits the same token width into smaller parts.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public int NumHeads { get; set; } = 8;

    /// <summary>Gets or sets the number of transformer blocks.</summary>
    /// <value>Defaults to 3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each block gives columns another chance to exchange information. Start with
    /// three and try fewer if training is slow or the model memorizes the data.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(3, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public int NumLayers { get; set; } = 3;

    /// <summary>
    /// Gets or sets the feed-forward width after the activation as a multiple of <see cref="EmbeddingDimension"/>.
    /// </summary>
    /// <value>Defaults to 4/3, the authors' value for ReGLU. Use 2 for about the same size with ReLU or GELU.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This factor scales the hidden width inside each block. For example, a
    /// multiplier of 2 with 192 numbers per token gives 384 hidden values.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(4.0 / 3.0, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double FeedForwardMultiplier { get; set; } = 4.0 / 3.0;

    /// <summary>Gets the feed-forward width after the activation.</summary>
    /// <value>The product of <see cref="EmbeddingDimension"/> and <see cref="FeedForwardMultiplier"/>,
    /// rounded down to a whole number. The default width is 256.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This width is calculated for you. Change the token width or multiplier to
    /// adjust it. Gated activations first produce twice this many values and combine them in pairs.</para>
    /// </remarks>
    public int FeedForwardDimension => (int)(EmbeddingDimension * FeedForwardMultiplier);

    /// <summary>Gets or sets the activation of the feed-forward network.</summary>
    /// <value>Defaults to ReGLU.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> ReGLU and GEGLU use one part of the layer output to control how much of the
    /// other part passes through. ReLU and GELU act on each value directly.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TabularFeedForwardActivation.ReGLU, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public TabularFeedForwardActivation FeedForwardActivation { get; set; } = TabularFeedForwardActivation.ReGLU;

    /// <summary>Gets or sets the dropout on the attention weights.</summary>
    /// <value>Defaults to 0.2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> At 0.2 the model randomly drops about a fifth of the attention weights during
    /// training, encouraging it to use several relationships. Zero disables this step.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.2, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double AttentionDropoutRate { get; set; } = 0.2;

    /// <summary>Gets or sets the dropout after the feed-forward activation.</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This temporarily hides a fraction of the hidden values inside each block
    /// during training. Smaller rates keep more information on each step.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double FeedForwardDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the dropout on what each part of a block adds to its input.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each block adds a correction to what it received. This rate drops part of that
    /// correction during training while preserving the direct input path.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double ResidualDropoutRate { get; set; }

    /// <summary>
    /// Gets or sets whether a block normalizes what each part reads (true) or its sum with the input (false).
    /// </summary>
    /// <value>Defaults to true. The first block then has no attention norm, which the authors call crucial.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Normalization keeps the features on similar scales. The default applies it
    /// before each operation and skips it before the first attention step.</para>
    /// </remarks>
    public bool UsePreLayerNorm { get; set; } = true;

    /// <summary>Gets or sets the epsilon of every layer norm.</summary>
    /// <value>Defaults to 1e-5, PyTorch's value.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This small positive number keeps normalization stable when the features have
    /// almost identical values.</para>
    /// </remarks>
    public double LayerNormEpsilon { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets the scale of the initial tokens, which are uniform in <c>[-s/sqrt(d), s/sqrt(d)]</c>.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets the spread of the starting token values. Doubling the scale doubles
    /// the range of possible starting values.</para>
    /// </remarks>
    public double EmbeddingInitScale { get; set; } = 1.0;

    /// <summary>Gets or sets whether each numeric column adds a trainable vector of its own.</summary>
    /// <value>Defaults to true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A numeric value of zero produces only this column's learned offset. The offset
    /// can help the model tell which column a zero came from.</para>
    /// </remarks>
    public bool UseNumericalBias { get; set; } = true;

    /// <summary>Gets or sets whether each categorical column adds a trainable vector of its own.</summary>
    /// <value>Defaults to true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds a shared offset to all categories of the same column. For example,
    /// every colour can share a signal identifying the colour column.</para>
    /// </remarks>
    public bool UseCategoricalBias { get; set; } = true;

    /// <summary>
    /// Gets or sets the share of tokens the attention's keys and values are compressed to (Linformer), between 0 and 1.
    /// </summary>
    /// <value>Defaults to null, no compression. It saves time and memory on tables with hundreds of columns.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> On wide tables, a ratio of 0.5 lets each column attend to about half as many
    /// summaries. Choose a fraction strictly between zero and one, or leave it unset to keep every token.</para>
    /// </remarks>
    public double? KeyValueCompressionRatio { get; set; }

    /// <summary>
    /// Gets or sets whether keys and values share one compression matrix when <see cref="KeyValueCompressionRatio"/> is set.
    /// </summary>
    /// <value>Defaults to false, the authors' "headwise" sharing; true is their "key-value" sharing.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With compression enabled, sharing lets the same weights combine the columns
    /// for both matching and reading information. It reduces the number of learned weights.</para>
    /// </remarks>
    public bool ShareKeyValueCompression { get; set; }

    /// <summary>Gets or sets the learning rate of the default AdamW optimizer.</summary>
    /// <value>Defaults to 1e-4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how much the optimizer can change the weights on each step. A
    /// smaller positive value can make unstable training smoother.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1e-4, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the weight decay of the default AdamW optimizer. The tokens, the biases and
    /// the norms of the blocks are never decayed.
    /// </summary>
    /// <value>Defaults to 1e-5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A positive value gently shrinks eligible weights during training. This may
    /// reduce overfitting. Zero switches off weight decay.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1e-5, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double WeightDecay { get; set; } = 1e-5;

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        Require(EmbeddingDimension, nameof(EmbeddingDimension));
        Require(NumHeads, nameof(NumHeads));
        Require(NumLayers, nameof(NumLayers));
        if (EmbeddingDimension % NumHeads != 0)
            throw new ArgumentException($"EmbeddingDimension ({EmbeddingDimension}) must be divisible by NumHeads ({NumHeads}).");
        Require(FeedForwardMultiplier, nameof(FeedForwardMultiplier));
        if (!Enum.IsDefined(typeof(TabularFeedForwardActivation), FeedForwardActivation))
            throw new ArgumentOutOfRangeException(nameof(FeedForwardActivation), FeedForwardActivation,
                "Choose a defined tabular feed-forward activation.");
        Require(FeedForwardDimension, nameof(FeedForwardDimension));
        RequireRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireRate(FeedForwardDropoutRate, nameof(FeedForwardDropoutRate));
        RequireRate(ResidualDropoutRate, nameof(ResidualDropoutRate));
        Require(LayerNormEpsilon, nameof(LayerNormEpsilon));
        Require(EmbeddingInitScale, nameof(EmbeddingInitScale));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        if (KeyValueCompressionRatio is double ratio && !(ratio > 0 && ratio < 1))
            throw new ArgumentException($"KeyValueCompressionRatio is {ratio}, but it must be between 0 and 1, or null for no compression.");
        if (ShareKeyValueCompression && KeyValueCompressionRatio is null)
            throw new ArgumentException("ShareKeyValueCompression needs KeyValueCompressionRatio to be set.");
    }

    /// <summary>Creates a copy of the settings.</summary>
    /// <returns>A new instance with the same values.</returns>
    public FTTransformerOptions<T> Clone() => new(this);
}
