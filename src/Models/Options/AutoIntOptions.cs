namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of AutoInt, a network that finds which combinations of columns matter by letting the columns attend to each other.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reference: Song et al. 2019, "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks". The
/// defaults are those of section 5.1.4; the optional parts default to those of the authors' code. The authors train with
/// batches of 1024 rows and replace a number <c>z</c> above 2 by <c>log(z)^2</c> before training.
/// </para>
/// <para>
/// <b>For Beginners:</b> The defaults suit most tables. For small tables set <see cref="AttentionDropoutRate"/> or
/// <see cref="EmbeddingDropoutRate"/> above 0. To add an ordinary network beside the attention (the paper's AutoInt+), set
/// <see cref="DeepHiddenDimensions"/>:
/// <code>
/// var options = new AutoIntOptions&lt;double&gt; { DeepHiddenDimensions = new[] { 400, 400 } };
/// </code>
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Song et al. 2019 (AutoInt): authors' recipe does not apply global gradient norm clipping")]
public class AutoIntOptions<T> : TabularNetworkOptions
{
    /// <summary>Initializes the settings with the paper's defaults.</summary>
    public AutoIntOptions()
    {
        // The authors train without gradient clipping.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public AutoIntOptions(AutoIntOptions<T> other) : base(other)
    {
        EmbeddingDimension = other.EmbeddingDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        AttentionDimension = other.AttentionDimension;
        UseResidual = other.UseResidual;
        AttentionDropoutRate = other.AttentionDropoutRate;
        EmbeddingDropoutRate = other.EmbeddingDropoutRate;
        EmbeddingInitScale = other.EmbeddingInitScale;
        UseFirstOrderTerm = other.UseFirstOrderTerm;
        DeepHiddenDimensions = other.DeepHiddenDimensions?.ToArray();
        DeepDropoutRate = other.DeepDropoutRate;
        UseDeepBatchNorm = other.UseDeepBatchNorm;
        DeepBatchNormDecay = other.DeepBatchNormDecay;
        LearningRate = other.LearningRate;
    }

    /// <summary>Gets or sets the width of the vector each column becomes.</summary>
    /// <value>Defaults to 16.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each input column gets this many numbers to describe its value. A wider vector
    /// can encode more detail and needs more memory.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(16, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int EmbeddingDimension { get; set; } = 16;

    /// <summary>
    /// Gets or sets the number of interacting layers. One layer builds pairs of columns, each further layer combines the
    /// results of the one before.
    /// </summary>
    /// <value>Defaults to 3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The first layer can learn pairs such as age and income. Later layers can
    /// combine those pairs into more complex patterns.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(3, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int NumLayers { get; set; } = 3;

    /// <summary>Gets or sets the number of attention heads, each of which can find another kind of combination.</summary>
    /// <value>Defaults to 2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head learns which columns to compare. Two heads can focus on different
    /// relationships in the same row.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int NumHeads { get; set; } = 2;

    /// <summary>Gets or sets the attention width of one head.</summary>
    /// <value>Defaults to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head uses this many numbers for its comparisons. With two heads of width
    /// 32, each column leaves the layer with 64 numbers.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(32, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int AttentionDimension { get; set; } = 32;

    /// <summary>Gets or sets whether each interacting layer adds its projected input, which keeps the simpler combinations.</summary>
    /// <value>Defaults to true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Keeping a direct path for the input lets the network reuse simple signals
    /// after it learns more complicated combinations.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public bool UseResidual { get; set; } = true;

    /// <summary>Gets or sets the dropout on the attention weights.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> During training, a rate of 0.1 randomly drops about one in ten attention
    /// weights. This can reduce reliance on a few column pairs. Zero disables it.</para>
    /// </remarks>
    public double AttentionDropoutRate { get; set; }

    /// <summary>Gets or sets the dropout on the embedded columns.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This hides a random fraction of the encoded inputs during training so that
    /// other features have to help. Zero keeps every input.</para>
    /// </remarks>
    public double EmbeddingDropoutRate { get; set; }

    /// <summary>Gets or sets the standard deviation of the initial embeddings.</summary>
    /// <value>Defaults to 0.01.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This positive number sets the spread of the starting vectors. A smaller value
    /// makes them more alike before training.</para>
    /// </remarks>
    public double EmbeddingInitScale { get; set; } = 0.01;

    /// <summary>Gets or sets whether a linear term lets every column count on its own.</summary>
    /// <value>Defaults to false.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Enable this when a single column, such as price, may strongly affect the
    /// answer even without any interaction with other columns.</para>
    /// </remarks>
    public bool UseFirstOrderTerm { get; set; }

    /// <summary>
    /// Gets or sets the hidden widths of a feed-forward network that runs beside the interacting layers (AutoInt+).
    /// </summary>
    /// <value>Defaults to null, no such network.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> For example, <c>[64, 32]</c> adds two layers with 64 and 32 units. Each width
    /// must be positive. Leave this unset to use the standard AutoInt model.</para>
    /// </remarks>
    public int[]? DeepHiddenDimensions { get; set; }

    /// <summary>Gets or sets the dropout after every hidden layer of the feed-forward network.</summary>
    /// <value>Defaults to 0.5. It has no effect without <see cref="DeepHiddenDimensions"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A rate of 0.5 hides roughly half of each hidden layer's outputs during
    /// training. Set this to zero to keep all of them in the optional branch.</para>
    /// </remarks>
    public double DeepDropoutRate { get; set; } = 0.5;

    /// <summary>Gets or sets whether the feed-forward network normalizes each hidden layer over the batch.</summary>
    /// <value>Defaults to false. It needs <see cref="DeepHiddenDimensions"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Batch normalization uses statistics from several rows to keep the hidden
    /// features on similar scales. Configure at least one hidden layer before enabling it.</para>
    /// </remarks>
    public bool UseDeepBatchNorm { get; set; }

    /// <summary>Gets or sets how much of its running statistics that batch norm keeps per step.</summary>
    /// <value>Defaults to 0.995. It has no effect without <see cref="UseDeepBatchNorm"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> At 0.995 the running estimate keeps 99.5% of its previous value and uses 0.5%
    /// from the latest batch. Smaller values follow recent batches more closely.</para>
    /// </remarks>
    public double DeepBatchNormDecay { get; set; } = 0.995;

    /// <summary>Gets or sets the learning rate of the default Adam optimizer.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This positive value controls the size of each adjustment to the weights. A
    /// smaller step can help when the training loss jumps up and down.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1e-3, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public double LearningRate { get; set; } = 1e-3;

    /// <inheritdoc/>
    public override void Validate(int columnCount)
    {
        base.Validate(columnCount);
        Require(EmbeddingDimension, nameof(EmbeddingDimension));
        Require(NumLayers, nameof(NumLayers));
        Require(NumHeads, nameof(NumHeads));
        Require(AttentionDimension, nameof(AttentionDimension));
        RequireRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireRate(EmbeddingDropoutRate, nameof(EmbeddingDropoutRate));
        Require(EmbeddingInitScale, nameof(EmbeddingInitScale));
        RequireRate(DeepDropoutRate, nameof(DeepDropoutRate));
        Require(LearningRate, nameof(LearningRate));
        foreach (int width in DeepHiddenDimensions ?? Array.Empty<int>())
            Require(width, nameof(DeepHiddenDimensions));
        if (UseDeepBatchNorm && DeepHiddenDimensions is not { Length: > 0 })
            throw new ArgumentException("UseDeepBatchNorm needs DeepHiddenDimensions to be set.");
        if (!(DeepBatchNormDecay > 0 && DeepBatchNormDecay < 1))
            throw new ArgumentException($"DeepBatchNormDecay is {DeepBatchNormDecay}, but it must be between 0 and 1.");
    }

    /// <summary>Creates a copy of the settings.</summary>
    /// <returns>A new instance with the same values.</returns>
    public AutoIntOptions<T> Clone() => new(this);
}
