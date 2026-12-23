namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TEST (Text Embedding for Seasonality and Trend — Generating Text-Aligned Embeddings for Time Series).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TEST generates text-prototype-aligned embeddings for time series by leveraging pretrained
/// language model knowledge. It translates seasonal/trend patterns into text descriptions
/// and aligns time series embeddings to these text prototypes.
/// </para>
/// <para>
/// <b>Reference:</b> Sun et al., "TEST: Text Prototype Aligned Embedding to Activate LLM's Ability for Time Series", 2024.
/// </para>
/// </remarks>
public class TESTOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>Creates options with the default values.</summary>
    public TESTOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public TESTOptions(TESTOptions<T> other) : base(other)
    {
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        HiddenDimension = other.HiddenDimension;
        TextEmbeddingDimension = other.TextEmbeddingDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        NumPrototypes = other.NumPrototypes;
        AlignmentWeight = other.AlignmentWeight;
    }

    /// <summary>Number of past time steps the model reads as context.</summary>
    public int ContextLength { get; set; } = 512;
    /// <summary>Number of future time steps to forecast.</summary>
    public int ForecastHorizon { get; set; } = 96;
    /// <summary>Number of time steps in each patch the series is split into.</summary>
    public int PatchLength { get; set; } = 16;
    /// <summary>Width of the model's hidden representations.</summary>
    public int HiddenDimension { get; set; } = 768;
    /// <summary>Number of transformer layers.</summary>
    public int NumLayers { get; set; } = 6;
    /// <summary>Number of attention heads.</summary>
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the text embedding dimension from the language model: the width of the encoder's patch embeddings
    /// and of the text prototypes they are aligned to.
    /// </summary>
    /// <value>Defaults to 768 (BERT-base dimension).</value>
    public int TextEmbeddingDimension { get; set; } = 768;

    /// <summary>
    /// Gets or sets the number of text prototypes for alignment: the rows of the prototype bank, and the features of
    /// the text-prototype-aligned contrast.
    /// </summary>
    /// <value>Defaults to 64.</value>
    public int NumPrototypes { get; set; } = 64;

    /// <summary>
    /// Gets or sets the weight of the text-prototype-aligned contrast (Sun et al. 2023, Eq. 3), averaged over the
    /// prototypes, in the training loss next to the forecast loss. Zero trains on the forecast loss alone.
    /// </summary>
    /// <value>Defaults to 0.1.</value>
    public double AlignmentWeight { get; set; } = 0.1;

    /// <inheritdoc/>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a size or count is not positive, when
    /// <see cref="AlignmentWeight"/> is negative or not finite, or when the dropout rate is not in [0, 1).</exception>
    public override void Validate()
    {
        base.Validate();
        Guard.Positive(ContextLength, nameof(ContextLength));
        Guard.Positive(ForecastHorizon, nameof(ForecastHorizon));
        Guard.Positive(PatchLength, nameof(PatchLength));
        Guard.Positive(HiddenDimension, nameof(HiddenDimension));
        Guard.Positive(TextEmbeddingDimension, nameof(TextEmbeddingDimension));
        Guard.Positive(NumLayers, nameof(NumLayers));
        Guard.Positive(NumHeads, nameof(NumHeads));
        Guard.Positive(NumPrototypes, nameof(NumPrototypes));
        if (AlignmentWeight < 0 || double.IsNaN(AlignmentWeight) || double.IsInfinity(AlignmentWeight))
            throw new ArgumentOutOfRangeException(nameof(AlignmentWeight), AlignmentWeight, "The alignment weight must be finite and non-negative.");
    }
}
