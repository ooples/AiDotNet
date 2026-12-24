namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TabTransformer.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// TabTransformer applies transformer self-attention only to categorical features,
/// while keeping numerical features in their original form. The transformed categorical
/// embeddings are concatenated with numerical features for prediction.
/// </para>
/// <para>
/// <b>For Beginners:</b> TabTransformer treats categorical features specially:
///
/// Key ideas:
/// 1. **Categorical Embeddings**: Each category value gets a learned vector
/// 2. **Transformer for Categories**: Self-attention captures relationships between categories
/// 3. **Numerical Features Unchanged**: Numbers pass through directly
/// 4. **Concatenation**: Transformed categories + numbers → MLP → prediction
///
/// Why this works:
/// - Categorical features often have complex interactions (e.g., city + job type)
/// - Transformer attention can learn these interactions automatically
/// - Numerical features don't need the same treatment
///
/// Example:
/// <code>
/// var options = new TabTransformerOptions&lt;double&gt;
/// {
///     EmbeddingDimension = 32,
///     NumHeads = 8,
///     NumLayers = 6,
///     CategoricalCardinalities = new[] { 5, 10, 20 }  // 3 categorical features
/// };
/// var model = new TabTransformerClassifier&lt;double&gt;(numNumerical: 5, numClasses: 3, options);
/// </code>
/// </para>
/// <para>
/// Reference: "TabTransformer: Tabular Data Modeling Using Contextual Embeddings" (2020)
/// </para>
/// </remarks>
public class TabTransformerOptions<T> : RiskModelOptions<T>
{
    /// <summary>Initializes a new instance with default values.</summary>
    public TabTransformerOptions() { }

    /// <summary>Initializes a new instance by copying every property from another instance.</summary>
    /// <param name="other">The instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    /// <remarks>
    /// <para>
    /// EVERY property is carried, including the inherited <c>ModelOptions.Seed</c> -- which is
    /// declared on a base class rather than in this file, so a constructor written from the local
    /// declarations alone would silently drop it and the clone would lose its configured seed.
    /// </para>
    /// <para>
    /// Collection properties are CLONED, not assigned: a bare assignment leaves the clone and
    /// the original writing through the same buffer, so mutating one silently reconfigures the
    /// other. A null source stays null rather than becoming an empty collection.
    /// </para>
    /// </remarks>
    public TabTransformerOptions(TabTransformerOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        Seed = other.Seed;

        // BEFORE CategoricalCardinalities: that property's setter validates the two against each
        // other, so assigning the cardinalities first rejects a perfectly valid source.
        NumCategoricalFeatures = other.NumCategoricalFeatures;

        EmbeddingDimension = other.EmbeddingDimension;
        HiddenDimension = other.HiddenDimension;
        NumHeads = other.NumHeads;
        NumLayers = other.NumLayers;
        DropoutRate = other.DropoutRate;
        FeedForwardMultiplier = other.FeedForwardMultiplier;
        UseLayerNorm = other.UseLayerNorm;
        UseColumnEmbedding = other.UseColumnEmbedding;
        EmbeddingInitScale = other.EmbeddingInitScale;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;

        // An empty array rather than a suppressed null. MLPHiddenDimensions is declared
        // non-nullable, so a null source already violates its own contract; propagating that with a
        // null-forgiving operator carries the violation into the clone and defers the failure to
        // whichever layer-builder dereferences it next.
        MLPHiddenDimensions = other.MLPHiddenDimensions is null
            ? []
            : (int[])other.MLPHiddenDimensions.Clone();
        CategoricalCardinalities = other.CategoricalCardinalities is null
            ? null
            : (int[])other.CategoricalCardinalities.Clone();
        NumFeatures = other.NumFeatures;
        ConfidenceLevel = other.ConfidenceLevel;
        TimeHorizon = other.TimeHorizon;
        LossFunction = other.LossFunction;
        EncoderLayerCount = other.EncoderLayerCount;
    }

    /// <summary>
    /// Gets or sets the cardinalities of categorical features.
    /// </summary>
    /// <value>Array of cardinalities, or null if no categorical features.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Cardinality is the number of unique values a category can have.
    /// For example:
    /// - Gender (Male, Female, Other) has cardinality 3
    /// - US State has cardinality 50
    ///
    /// Set this to null if you only have numerical features.
    /// </para>
    /// </remarks>
    private int[]? _categoricalCardinalities;

    /// <summary>Number of distinct values of each categorical column, in column order; null when there are no categorical columns.</summary>
    public int[]? CategoricalCardinalities
    {
        get => _categoricalCardinalities;
        set => _categoricalCardinalities = value;
    }

    /// <summary>
    /// Gets or sets the embedding dimension for categorical features.
    /// </summary>
    /// <value>The embedding dimension, defaulting to 32.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each category value is represented as a vector of this size:
    /// - Smaller (16-32): Faster, good for simpler categorical relationships
    /// - Larger (32-64): More capacity for complex relationships
    /// </para>
    /// </remarks>
    public int EmbeddingDimension { get; set; } = 32;

    /// <summary>
    /// Hidden dimension size for transformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the width of the internal representations.
    /// Larger values can capture more complex patterns but cost more to train.
    /// </para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 128;

    /// <summary>
    /// Number of attention heads. Must evenly divide <see cref="EmbeddingDimension"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Multiple heads let the model focus on different
    /// relationships at the same time. Must evenly divide EmbeddingDimension.
    /// </para>
    /// </remarks>
    private int _numHeads = 8;

    /// <summary>Number of attention heads in each transformer block.</summary>
    public int NumHeads
    {
        get => _numHeads;
        set => _numHeads = value;
    }

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> More layers means a deeper model that can learn
    /// richer patterns, but it is slower to train.
    /// </para>
    /// </remarks>
    public int NumLayers { get; set; } = 6;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dropout helps prevent overfitting by randomly
    /// turning off some neurons during training.
    /// </para>
    /// </remarks>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the feed-forward dimension multiplier.
    /// </summary>
    /// <value>The multiplier, defaulting to 4.</value>
    public int FeedForwardMultiplier { get; set; } = 4;

    /// <summary>
    /// Gets the feed-forward network dimension.
    /// </summary>
    /// <remarks>
    /// Computed from <see cref="HiddenDimension"/>, not <see cref="EmbeddingDimension"/>: the
    /// feature tokenizer embeds each feature into HiddenDimension, so that is the transformer's
    /// token width and the base the 4x feed-forward expansion applies to. The previous formula
    /// used EmbeddingDimension, which this model never passes to layer construction, so the
    /// computed value (32 x 4 = 128) bore no relation to the width actually built
    /// (128 x 4 = 512) -- and nothing read it, so the discrepancy was invisible.
    /// </remarks>
    public int FeedForwardDimension => HiddenDimension * FeedForwardMultiplier;

    /// <summary>
    /// Gets or sets whether to use layer normalization.
    /// </summary>
    /// <value>True to use layer normalization; false otherwise. Defaults to true.</value>
    public bool UseLayerNorm { get; set; } = true;

    /// <summary>
    /// Gets or sets the hidden dimensions for the MLP head.
    /// </summary>
    /// <value>Array of hidden dimensions, defaulting to [128, 64].</value>
    public int[] MLPHiddenDimensions { get; set; } = [128, 64];

    /// <summary>
    /// Gets or sets whether to use column embedding (add learnable column-specific vectors).
    /// </summary>
    /// <value>True to use column embedding; false otherwise. Defaults to true.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Column embedding adds position information:
    /// - The model knows which column each embedding came from
    /// - Helps distinguish between categories from different features
    /// </para>
    /// </remarks>
    public bool UseColumnEmbedding { get; set; } = true;

    /// <summary>
    /// Gets or sets the initialization scale for embeddings.
    /// </summary>
    /// <value>The initialization scale, defaulting to 0.01.</value>
    public double EmbeddingInitScale { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the AdamW learning rate used when no optimizer is supplied.
    /// </summary>
    /// <remarks>
    /// The TabTransformer paper tunes a constant AdamW learning rate between
    /// 1e-6 and 1e-3. The default 1e-4 is a stable midpoint for training from scratch.
    /// </remarks>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the decoupled AdamW weight-decay coefficient used when no optimizer is supplied.
    /// </summary>
    /// <remarks>
    /// The paper tunes weight decay between 1e-6 and 1e-1. A conservative 1e-5 default
    /// regularizes the transformer without dominating small regression objectives.
    /// </remarks>
    public double WeightDecay { get; set; } = 1e-5;

    // Backing field for NumCategoricalFeatures
    private int? _numCategoricalFeatures;

    /// <summary>
    /// Gets or sets the number of categorical features.
    /// </summary>
    /// <value>
    /// Defaults to the length of <see cref="CategoricalCardinalities"/> if set, otherwise 0
    /// (meaning no categorical features).
    /// </value>
    /// <remarks>
    /// <para>
    /// When <see cref="CategoricalCardinalities"/> is set, the getter returns its length
    /// unless explicitly overridden. Setting to 0 clears the override so the value is
    /// inferred from <see cref="CategoricalCardinalities"/> again (it does NOT disable
    /// categorical features if <see cref="CategoricalCardinalities"/> is still set).
    /// To truly disable categorical features, set <see cref="CategoricalCardinalities"/>
    /// to null.
    /// </para>
    /// </remarks>
    public int NumCategoricalFeatures
    {
        get => _numCategoricalFeatures ?? CategoricalCardinalities?.Length ?? 0;
        set
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(value), "NumCategoricalFeatures cannot be negative.");
            if (value > 0 && CategoricalCardinalities != null && value != CategoricalCardinalities.Length)
                throw new ArgumentException(
                    $"NumCategoricalFeatures ({value}) must match CategoricalCardinalities.Length ({CategoricalCardinalities.Length}) when CategoricalCardinalities is set.",
                    nameof(value));
            _numCategoricalFeatures = value == 0 ? null : value;
        }
    }

    /// <summary>
    /// Checks the relationships between these options, which individual setters cannot.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a value is not positive.</exception>
    /// <exception cref="ArgumentException">Thrown when two options contradict each other.</exception>
    /// <remarks>
    /// <para>
    /// These checks used to live in the setters, which made them order-dependent: assigning
    /// NumHeads before EmbeddingDimension compared it against the default rather than the intended
    /// value, so the same pair of assignments succeeded or threw depending only on their order.
    /// </para>
    /// <para>
    /// Worse, the enforcement was one-sided. NumHeads required that it divide EmbeddingDimension,
    /// but EmbeddingDimension was a plain auto-property accepting anything, so setting NumHeads
    /// first and EmbeddingDimension second produced an invalid object with no error at all.
    /// </para>
    /// <para>
    /// Validating the relationship in one place removes both problems: any assignment order is
    /// allowed while configuring, and the invariant is checked once, before the options are used.
    /// This is the arrangement scikit-learn requires of its estimators, for the same reason.
    /// </para>
    /// </remarks>
    public void Validate()
    {
        if (EmbeddingDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(EmbeddingDimension), EmbeddingDimension, "EmbeddingDimension must be positive.");
        if (NumHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(NumHeads), NumHeads, "NumHeads must be positive.");

        if (EmbeddingDimension % NumHeads != 0)
            throw new ArgumentException(
                $"NumHeads ({NumHeads}) must evenly divide EmbeddingDimension ({EmbeddingDimension}).",
                nameof(NumHeads));

        if (CategoricalCardinalities != null && _numCategoricalFeatures.HasValue
            && CategoricalCardinalities.Length != _numCategoricalFeatures.Value)
        {
            throw new ArgumentException(
                $"CategoricalCardinalities.Length ({CategoricalCardinalities.Length}) must match "
                + $"NumCategoricalFeatures ({_numCategoricalFeatures.Value}).",
                nameof(CategoricalCardinalities));
        }
    }
}
