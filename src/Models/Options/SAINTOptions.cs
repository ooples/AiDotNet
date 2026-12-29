using AiDotNet.ActivationFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for SAINT (Self-Attention and Intersample Attention Transformer).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// SAINT combines two types of attention:
/// 1. Self-attention over features (column attention, like FT-Transformer)
/// 2. Inter-sample attention (row attention, comparing samples within a batch)
/// </para>
/// <para>
/// <b>For Beginners:</b> SAINT is powerful because it learns two things:
///
/// - **Column attention**: Which features are related to each other?
/// - **Row attention**: Which training samples are similar?
///
/// This dual attention makes SAINT especially good when similar samples
/// share patterns that are useful for prediction.
///
/// Example:
/// <code>
/// var options = new SAINTOptions&lt;double&gt;
/// {
///     EmbeddingDimension = 32,
///     UseIntersampleAttention = true
/// };
/// var model = new SAINTClassifier&lt;double&gt;(numFeatures: 10, numClasses: 3, options);
/// </code>
/// </para>
/// <para>
/// Reference: "SAINT: Improved Neural Networks for Tabular Data via Row Attention
/// and Contrastive Pre-Training" (2021)
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Somepalli et al. 2021 (SAINT): authors' recipe does not apply global gradient norm clipping")]
public class SAINTOptions<T> : RiskModelOptions<T>
{
    private int? _numHeads;
    private int? _numLayers;
    private double? _dropoutRate;

    /// <summary>Creates the options with the defaults of the authors' code.</summary>
    public SAINTOptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>
    /// Gets or sets the embedding dimension for features.
    /// </summary>
    /// <value>The embedding dimension, defaulting to 32.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each feature is converted to a vector of this size.
    /// Larger values can capture more complex patterns but cost more to train.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(32, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public int EmbeddingDimension { get; set; } = 32;

    /// <summary>
    /// Gets or sets the hidden width of the small network that embeds each numeric feature.
    /// </summary>
    /// <value>The hidden width, defaulting to 100.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A number such as an age is turned into a vector by a small network of its own.
    /// Higher values let that network draw finer distinctions but require more compute.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(100, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public int HiddenDimension { get; set; } = 100;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Multiple heads allow the model to focus on
    /// different relationships at the same time.
    /// </para>
    /// </remarks>
    /// <value>By default 4, or 8 without <see cref="UseIntersampleAttention"/>, as the authors' code sets it.</value>
    [AiDotNet.Attributes.PaperDefault(4, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public int NumHeads
    {
        get => _numHeads ?? (UseIntersampleAttention ? 4 : 8);
        set => _numHeads = value;
    }

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> More layers mean a deeper model that can capture
    /// richer interactions, but it trains more slowly.
    /// </para>
    /// </remarks>
    /// <value>By default 1, or 6 without <see cref="UseIntersampleAttention"/>, as the authors' code sets it.</value>
    [AiDotNet.Attributes.PaperDefault(1, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public int NumLayers
    {
        get => _numLayers ?? (UseIntersampleAttention ? 1 : 6);
        set => _numLayers = value;
    }

    /// <summary>
    /// Gets or sets the feed-forward dimension multiplier.
    /// </summary>
    /// <value>The multiplier, defaulting to 4.</value>
    [AiDotNet.Attributes.PaperDefault(4, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public int FeedForwardMultiplier { get; set; } = 4;

    /// <summary>
    /// Gets the width of the feed-forward networks between columns, <see cref="EmbeddingDimension"/> times
    /// <see cref="FeedForwardMultiplier"/>. Between rows, whose tokens are joined, it is wider by the number of tokens.
    /// </summary>
    public int FeedForwardDimension => EmbeddingDimension * FeedForwardMultiplier;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout helps prevent overfitting by randomly
    /// turning off parts of the network during training. It acts in the feed-forward networks.
    /// </para>
    /// </remarks>
    /// <value>By default 0.8, or 0.1 without <see cref="UseIntersampleAttention"/>, as in the paper.</value>
    [AiDotNet.Attributes.PaperDefault(0.8, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public double DropoutRate
    {
        get => _dropoutRate ?? (UseIntersampleAttention ? 0.8 : 0.1);
        set => _dropoutRate = value;
    }

    /// <summary>
    /// Gets or sets how many rows are predicted together, and so can attend to each other.
    /// </summary>
    /// <value>The number of rows, defaulting to 256, the batch size of the paper. Train with batches of this size.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> SAINT compares rows in a batch to each other.
    /// This value controls how many rows it can compare at once.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(256, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public int BatchSize { get; set; } = 256;

    /// <summary>
    /// Gets or sets whether to use inter-sample (row) attention.
    /// </summary>
    /// <value>True to use inter-sample attention; false otherwise. Defaults to true.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Inter-sample attention compares each sample in a batch
    /// to other samples. This helps when similar samples share useful patterns.
    /// Set to false for faster training if your samples are independent.
    /// </para>
    /// </remarks>
    public bool UseIntersampleAttention { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to use layer normalization.
    /// </summary>
    /// <value>True to use layer normalization; false otherwise. Defaults to true.</value>
    public bool UseLayerNorm { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to use pre-norm (norm before attention) or post-norm.
    /// </summary>
    /// <value>True for pre-norm; false for post-norm. Defaults to true.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pre-norm places layer normalization before attention,
    /// which often leads to more stable training with deeper models. The authors' code does this; the
    /// equations in the paper normalize what each part adds instead, which false gives.
    /// </para>
    /// </remarks>
    public bool UsePreNorm { get; set; } = true;

    /// <summary>
    /// Gets or sets the hidden dimensions for the MLP head.
    /// </summary>
    /// <value>Array of hidden dimensions, defaulting to [1000].</value>
    public int[] MLPHiddenDimensions { get; set; } = [1000];

    /// <summary>
    /// Gets or sets the cardinalities of categorical features.
    /// </summary>
    /// <value>Array of cardinalities, or null if no categorical features.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If you have categorical features, specify how many
    /// unique values each one can have. Set to null for purely numerical data. In a table
    /// with both kinds, the categorical features are the last columns, as whole numbers from 0.
    /// </para>
    /// </remarks>
    public int[]? CategoricalCardinalities { get; set; }

    /// <summary>
    /// Gets or sets the standard deviation of the initial embeddings of the categories, the [CLS] token and missing values.
    /// </summary>
    /// <value>The standard deviation, defaulting to 1.</value>
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "Somepalli et al. 2021, appendix C, and the authors' code (train.py, models/)")]
    public double EmbeddingInitScale { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the activation function of the prediction head's hidden layers.
    /// </summary>
    /// <value>The activation function, defaulting to ReLU.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The head turns what the attention layers found into the prediction.
    /// This function lets it learn more than straight lines.
    /// </para>
    /// </remarks>
    public IActivationFunction<T>? HiddenActivation { get; set; } = new ReLUActivation<T>();

    /// <summary>
    /// Gets or sets the hidden layer vector activation function (alternative to scalar activation).
    /// </summary>
    /// <value>The vector activation function, or null to use scalar activation.</value>
    public IVectorActivationFunction<T>? HiddenVectorActivation { get; set; }

    /// <summary>
    /// Validates that the options are consistent (e.g., that every size is positive).
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when options are inconsistent.</exception>
    public void Validate()
    {
        if (EmbeddingDimension <= 0)
            throw new ArgumentException($"{nameof(EmbeddingDimension)} must be positive, got {EmbeddingDimension}.");
        if (NumHeads <= 0)
            throw new ArgumentException($"{nameof(NumHeads)} must be positive, got {NumHeads}.");
        if (NumLayers <= 0)
            throw new ArgumentException($"{nameof(NumLayers)} must be positive, got {NumLayers}.");
        if (HiddenDimension <= 0)
            throw new ArgumentException($"{nameof(HiddenDimension)} must be positive, got {HiddenDimension}.");
        if (FeedForwardMultiplier <= 0)
            throw new ArgumentException($"{nameof(FeedForwardMultiplier)} must be positive, got {FeedForwardMultiplier}.");
        if (BatchSize <= 0)
            throw new ArgumentException($"{nameof(BatchSize)} must be positive, got {BatchSize}.");
        if (!(DropoutRate >= 0 && DropoutRate < 1))
            throw new ArgumentException($"{nameof(DropoutRate)} must be at least 0 and below 1, got {DropoutRate}.");
    }
}
