namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of GANDALF, a small network for tables that learns in several stages which features to use.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Joseph and Raj 2022, "GANDALF: Gated Adaptive Network for Deep Automated Learning of Features". The defaults
/// are those of the authors' <c>pytorch_tabular</c> package, which trains for 10 epochs with batches of 64 rows.
/// </para>
/// <para>
/// <b>For Beginners:</b> The defaults work for most tables, and there is little to tune: try more or fewer
/// <see cref="NumStages"/> first, then <see cref="DropoutRate"/> when the network fits the training data too closely.
/// </para>
/// </remarks>
public class GANDALFOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the authors' defaults.</summary>
    public GANDALFOptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public GANDALFOptions(GANDALFOptions<T> other) : base(other)
    {
        NumStages = other.NumStages;
        DropoutRate = other.DropoutRate;
        InitialFeatureSparsity = other.InitialFeatureSparsity;
        LearnSparsity = other.LearnSparsity;
        UseInputBatchNorm = other.UseInputBatchNorm;
        VirtualBatchSize = other.VirtualBatchSize;
        CategoricalEmbeddingDimensions = other.CategoricalEmbeddingDimensions?.ToArray();
        EmbeddingDropoutRate = other.EmbeddingDropoutRate;
        StartFromTargetMean = other.StartFromTargetMean;
        LearningRate = other.LearningRate;
    }

    /// <summary>
    /// Gets or sets the number of stages. Each picks features and combines them with what the stages before it found.
    /// </summary>
    /// <value>Defaults to 6.</value>
    [AiDotNet.Attributes.PaperDefault(6, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public int NumStages { get; set; } = 6;

    /// <summary>Gets or sets the dropout after every stage.</summary>
    /// <value>Defaults to 0.</value>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the share of the features each stage ignores at the start, from 0 to 1.</summary>
    /// <value>Defaults to 0.3.</value>
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public double InitialFeatureSparsity { get; set; } = 0.3;

    /// <summary>Gets or sets whether training changes how many features each stage ignores.</summary>
    /// <value>Defaults to true.</value>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public bool LearnSparsity { get; set; } = true;

    /// <summary>Gets or sets whether the numeric columns are normalized over the batch.</summary>
    /// <value>Defaults to true, so the columns need no scaling beforehand.</value>
    public bool UseInputBatchNorm { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of rows that are normalized together during training (ghost batch norm).
    /// </summary>
    /// <value>Defaults to null, the whole batch. It has no effect without <see cref="UseInputBatchNorm"/>.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains on a single row, which can't be split; GhostBatchNorm_NormalizesUnevenChunksAsTorchChunk and the ghost batch norm case of the reference values cover it.")]
    public int? VirtualBatchSize { get; set; }

    /// <summary>Gets or sets the length of the vector each categorical column becomes.</summary>
    /// <value>
    /// One length per categorical column, or null (the default) for half its number of categories rounded up, at most 50.
    /// </value>
    public int[]? CategoricalEmbeddingDimensions { get; set; }

    /// <summary>Gets or sets the dropout on the features before the first stage.</summary>
    /// <value>Defaults to 0.</value>
    public double EmbeddingDropoutRate { get; set; }

    /// <summary>
    /// Gets or sets whether a regression network starts from the average target of the first training batch.
    /// </summary>
    /// <value>Defaults to true. It has no effect on classification.</value>
    public bool StartFromTargetMean { get; set; } = true;

    /// <summary>Gets or sets the learning rate of the default Adam optimizer.</summary>
    /// <value>Defaults to 0.001.</value>
    [AiDotNet.Attributes.PaperDefault(1e-3, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public double LearningRate { get; set; } = 1e-3;

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        Require(NumStages, nameof(NumStages));
        RequireRate(DropoutRate, nameof(DropoutRate));
        if (!(InitialFeatureSparsity >= 0 && InitialFeatureSparsity <= 1))
            throw new ArgumentException($"InitialFeatureSparsity is {InitialFeatureSparsity}, but it must be from 0 to 1.");
        if (VirtualBatchSize is int rows && rows < 2)
            throw new ArgumentException($"VirtualBatchSize is {rows}, but a batch norm needs at least 2 rows. Use null for the whole batch.");
        NeuralNetworks.Layers.TabularFeatureEncoderLayer<T>.ResolveEmbeddingDimensions(CategoricalCardinalities, CategoricalEmbeddingDimensions);
        RequireRate(EmbeddingDropoutRate, nameof(EmbeddingDropoutRate));
        Require(LearningRate, nameof(LearningRate));
    }

    /// <summary>Creates a copy of the settings.</summary>
    /// <returns>A new instance with the same values.</returns>
    public GANDALFOptions<T> Clone() => new(this);
}
