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
    /// <remarks>
    /// <para><b>For Beginners:</b> Each stage picks useful inputs and refines the previous result. More stages
    /// can learn more complex combinations of columns but take longer to train.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(6, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public int NumStages { get; set; } = 6;

    /// <summary>Gets or sets the dropout after every stage.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A rate of 0.1 hides about one in ten output values after each stage during
    /// training. Zero leaves every output available.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the share of the features each stage ignores at the start, from 0 to 1.</summary>
    /// <value>Defaults to 0.3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A value of 0.3 starts each stage with about 30% of its features masked out.
    /// Increase this fraction to make stages focus on fewer inputs.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public double InitialFeatureSparsity { get; set; } = 0.3;

    /// <summary>Gets or sets whether training changes how many features each stage ignores.</summary>
    /// <value>Defaults to true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When enabled, a stage can adjust how selective it is as it learns. Turning
    /// this off keeps its initial selection threshold fixed.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Joseph and Raj 2022; the defaults of the authors' pytorch_tabular (GANDALFConfig)")]
    public bool LearnSparsity { get; set; } = true;

    /// <summary>Gets or sets whether the numeric columns are normalized over the batch.</summary>
    /// <value>Defaults to true, so the columns need no scaling beforehand.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This uses statistics from training rows to bring numeric columns such as age
    /// and income onto similar scales. Turn it off if you prefer to scale the data yourself.</para>
    /// </remarks>
    public bool UseInputBatchNorm { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of rows that are normalized together during training (ghost batch norm).
    /// </summary>
    /// <value>Defaults to null, the whole batch. It has no effect without <see cref="UseInputBatchNorm"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With batch normalization enabled, this splits a large training batch into
    /// smaller groups for averaging. Choose at least two rows per requested group or leave it unset to use the
    /// whole batch.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The generated test trains on a single row, which can't be split; GhostBatchNorm_NormalizesUnevenChunksAsTorchChunk and the ghost batch norm case of the reference values cover it.")]
    public int? VirtualBatchSize { get; set; }

    /// <summary>Gets or sets the length of the vector each categorical column becomes.</summary>
    /// <value>
    /// One length per categorical column, or null (the default) for half its number of categories rounded up, at most 50.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Supply one positive width per categorical column in the same order as the
    /// category counts. For example, a width of 3 represents every category in that column with three learned
    /// numbers.</para>
    /// </remarks>
    public int[]? CategoricalEmbeddingDimensions { get; set; }

    /// <summary>Gets or sets the dropout on the features before the first stage.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This hides some of the encoded inputs at random during training so the first
    /// stage can learn to use other clues. Zero leaves every feature visible.</para>
    /// </remarks>
    public double EmbeddingDropoutRate { get; set; }

    /// <summary>
    /// Gets or sets whether a regression network starts from the average target of the first training batch.
    /// </summary>
    /// <value>Defaults to true. It has no effect on classification.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> For a task such as predicting prices, the first batch's average price gives
    /// the model a starting estimate. Training then learns adjustments to that estimate.</para>
    /// </remarks>
    public bool StartFromTargetMean { get; set; } = true;

    /// <summary>Gets or sets the learning rate of the default Adam optimizer.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This positive value scales each adjustment made by the optimizer. If the loss
    /// swings widely from one step to the next, try a smaller value.</para>
    /// </remarks>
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
