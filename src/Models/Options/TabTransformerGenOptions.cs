namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TabTransformer-Gen, a generative model that uses contextual embeddings
/// from multi-head self-attention over categorical columns to generate realistic tabular data.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// TabTransformer-Gen adapts the TabTransformer architecture for data generation:
/// - Categorical columns get learned embeddings that attend to each other
/// - Continuous columns pass through with optional normalization
/// - A masked prediction objective trains the model to reconstruct missing columns
/// - Generation uses iterative masked prediction (like masked language modeling)
/// </para>
/// <para>
/// <b>For Beginners:</b> TabTransformer-Gen works like a fill-in-the-blank game:
///
/// 1. Each categorical column gets its own "word" (embedding)
/// 2. These words "talk to each other" through attention (e.g., "Occupation"
///    pays attention to "Education" because they're related)
/// 3. During training, we randomly mask some columns and ask the model to guess them
/// 4. During generation, we start with everything masked and iteratively fill in columns
///
/// Example:
/// <code>
/// var options = new TabTransformerGenOptions&lt;double&gt;
/// {
///     NumLayers = 6,
///     NumHeads = 8,
///     EmbeddingDimension = 32,
///     Epochs = 100
/// };
/// var gen = new TabTransformerGenGenerator&lt;double&gt;(options);
/// </code>
/// </para>
/// <para>
/// Reference: "TabTransformer: Tabular Data Modeling Using Contextual Embeddings"
/// (Huang et al., 2020) — adapted for generation with masked prediction
/// </para>
/// </remarks>
public class TabTransformerGenOptions<T> : SyntheticDataGeneratorOptions<T>
{
    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Number of layers, defaulting to 6.</value>
    public int NumLayers { get; set; } = 6;

    /// <summary>
    /// Gets or sets the number of attention heads per layer.
    /// </summary>
    /// <value>Number of heads, defaulting to 8.</value>
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the embedding dimension for each column.
    /// </summary>
    /// <value>Embedding dimension, defaulting to 32.</value>
    public int EmbeddingDimension { get; set; } = 32;

    /// <summary>
    /// Gets or sets the feed-forward dimension in each transformer block.
    /// </summary>
    /// <value>FFN dimension, defaulting to 128.</value>
    public int FeedForwardDimension { get; set; } = 128;

    /// <summary>
    /// Gets or sets the dropout rate.
    /// </summary>
    /// <value>Dropout rate, defaulting to 0.1.</value>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the largest fraction of columns to mask in a row during training.
    /// </summary>
    /// <value>
    /// Defaults to 1: each row hides between one and all of its columns, every number equally likely (TabMT, Gulati and
    /// Roysdon 2023, arXiv 2312.06089, Sec. 3: the masking probability of each row is drawn from U(0, 1)).
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training some columns are randomly hidden and the model learns to predict them.
    /// A new row is made from nothing, so the model must also have practised with every column hidden. With a value
    /// below 1 it has not, and the first columns of a new row are then guesses.
    /// </para>
    /// </remarks>
    public double MaskRatio { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets in how many passes the columns of a new row are filled in.
    /// </summary>
    /// <value>
    /// Defaults to 0: one pass per column, as TabMT generates (Gulati and Roysdon 2023, Sec. 3: one field at a time, in a
    /// random order). A smaller number than the columns is faster, but columns filled in together don't see each other.
    /// </value>
    public int GenerationSteps { get; set; } = 0;

    /// <summary>
    /// Gets or sets how many rows one training step learns from.
    /// </summary>
    /// <value>The batch size, defaulting to 64.</value>
    public int BatchSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <value>Number of epochs, defaulting to 100.</value>
    public int Epochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets the learning rate.
    /// </summary>
    /// <value>The learning rate, defaulting to 2e-3, the rate of TabMT (Gulati and Roysdon 2023, training details).</value>
    public double LearningRate { get; set; } = 2e-3;

    /// <summary>
    /// Gets or sets the number of VGM modes for continuous column transformation.
    /// </summary>
    /// <value>Number of modes, defaulting to 10.</value>
    public int VGMModes { get; set; } = 10;
}
