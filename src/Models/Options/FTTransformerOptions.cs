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
    [AiDotNet.Attributes.PaperDefault(192, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public int EmbeddingDimension { get; set; } = 192;

    /// <summary>Gets or sets the number of attention heads, each of which can follow a different relation between columns.</summary>
    /// <value>Defaults to 8.</value>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public int NumHeads { get; set; } = 8;

    /// <summary>Gets or sets the number of transformer blocks.</summary>
    /// <value>Defaults to 3.</value>
    [AiDotNet.Attributes.PaperDefault(3, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public int NumLayers { get; set; } = 3;

    /// <summary>
    /// Gets or sets the feed-forward width after the activation as a multiple of <see cref="EmbeddingDimension"/>.
    /// </summary>
    /// <value>Defaults to 4/3, the authors' value for ReGLU. Use 2 for about the same size with ReLU or GELU.</value>
    [AiDotNet.Attributes.PaperDefault(4.0 / 3.0, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double FeedForwardMultiplier { get; set; } = 4.0 / 3.0;

    /// <summary>Gets the feed-forward width after the activation.</summary>
    public int FeedForwardDimension => (int)(EmbeddingDimension * FeedForwardMultiplier);

    /// <summary>Gets or sets the activation of the feed-forward network.</summary>
    /// <value>Defaults to ReGLU.</value>
    [AiDotNet.Attributes.PaperDefault(TabularFeedForwardActivation.ReGLU, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public TabularFeedForwardActivation FeedForwardActivation { get; set; } = TabularFeedForwardActivation.ReGLU;

    /// <summary>Gets or sets the dropout on the attention weights.</summary>
    /// <value>Defaults to 0.2.</value>
    [AiDotNet.Attributes.PaperDefault(0.2, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double AttentionDropoutRate { get; set; } = 0.2;

    /// <summary>Gets or sets the dropout after the feed-forward activation.</summary>
    /// <value>Defaults to 0.1.</value>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double FeedForwardDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the dropout on what each part of a block adds to its input.</summary>
    /// <value>Defaults to 0.</value>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double ResidualDropoutRate { get; set; }

    /// <summary>
    /// Gets or sets whether a block normalizes what each part reads (true) or its sum with the input (false).
    /// </summary>
    /// <value>Defaults to true. The first block then has no attention norm, which the authors call crucial.</value>
    public bool UsePreLayerNorm { get; set; } = true;

    /// <summary>Gets or sets the epsilon of every layer norm.</summary>
    /// <value>Defaults to 1e-5, PyTorch's value.</value>
    public double LayerNormEpsilon { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets the scale of the initial tokens, which are uniform in <c>[-s/sqrt(d), s/sqrt(d)]</c>.
    /// </summary>
    /// <value>Defaults to 1.</value>
    public double EmbeddingInitScale { get; set; } = 1.0;

    /// <summary>Gets or sets whether each numeric column adds a trainable vector of its own.</summary>
    /// <value>Defaults to true.</value>
    public bool UseNumericalBias { get; set; } = true;

    /// <summary>Gets or sets whether each categorical column adds a trainable vector of its own.</summary>
    /// <value>Defaults to true.</value>
    public bool UseCategoricalBias { get; set; } = true;

    /// <summary>
    /// Gets or sets the share of tokens the attention's keys and values are compressed to (Linformer), between 0 and 1.
    /// </summary>
    /// <value>Defaults to null, no compression. It saves time and memory on tables with hundreds of columns.</value>
    public double? KeyValueCompressionRatio { get; set; }

    /// <summary>
    /// Gets or sets whether keys and values share one compression matrix when <see cref="KeyValueCompressionRatio"/> is set.
    /// </summary>
    /// <value>Defaults to false, the authors' "headwise" sharing; true is their "key-value" sharing.</value>
    public bool ShareKeyValueCompression { get; set; }

    /// <summary>Gets or sets the learning rate of the default AdamW optimizer.</summary>
    /// <value>Defaults to 1e-4.</value>
    [AiDotNet.Attributes.PaperDefault(1e-4, Source = "Gorishniy et al. 2021, 'Revisiting Deep Learning Models for Tabular Data', default FT-Transformer (rtdl make_default)")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the weight decay of the default AdamW optimizer. The tokens, the biases and
    /// the norms of the blocks are never decayed.
    /// </summary>
    /// <value>Defaults to 1e-5.</value>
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
