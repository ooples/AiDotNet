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
    [AiDotNet.Attributes.PaperDefault(16, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int EmbeddingDimension { get; set; } = 16;

    /// <summary>
    /// Gets or sets the number of interacting layers. One layer builds pairs of columns, each further layer combines the
    /// results of the one before.
    /// </summary>
    /// <value>Defaults to 3.</value>
    [AiDotNet.Attributes.PaperDefault(3, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int NumLayers { get; set; } = 3;

    /// <summary>Gets or sets the number of attention heads, each of which can find another kind of combination.</summary>
    /// <value>Defaults to 2.</value>
    [AiDotNet.Attributes.PaperDefault(2, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int NumHeads { get; set; } = 2;

    /// <summary>Gets or sets the attention width of one head.</summary>
    /// <value>Defaults to 32.</value>
    [AiDotNet.Attributes.PaperDefault(32, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public int AttentionDimension { get; set; } = 32;

    /// <summary>Gets or sets whether each interacting layer adds its projected input, which keeps the simpler combinations.</summary>
    /// <value>Defaults to true.</value>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Song et al. 2019, Sec. 5: embedding size 16, three layers, two heads, 32 hidden units; Adam at 0.001 in the authors' code")]
    public bool UseResidual { get; set; } = true;

    /// <summary>Gets or sets the dropout on the attention weights.</summary>
    /// <value>Defaults to 0.</value>
    public double AttentionDropoutRate { get; set; }

    /// <summary>Gets or sets the dropout on the embedded columns.</summary>
    /// <value>Defaults to 0.</value>
    public double EmbeddingDropoutRate { get; set; }

    /// <summary>Gets or sets the standard deviation of the initial embeddings.</summary>
    /// <value>Defaults to 0.01.</value>
    public double EmbeddingInitScale { get; set; } = 0.01;

    /// <summary>Gets or sets whether a linear term lets every column count on its own.</summary>
    /// <value>Defaults to false.</value>
    public bool UseFirstOrderTerm { get; set; }

    /// <summary>
    /// Gets or sets the hidden widths of a feed-forward network that runs beside the interacting layers (AutoInt+).
    /// </summary>
    /// <value>Defaults to null, no such network.</value>
    public int[]? DeepHiddenDimensions { get; set; }

    /// <summary>Gets or sets the dropout after every hidden layer of the feed-forward network.</summary>
    /// <value>Defaults to 0.5. It has no effect without <see cref="DeepHiddenDimensions"/>.</value>
    public double DeepDropoutRate { get; set; } = 0.5;

    /// <summary>Gets or sets whether the feed-forward network normalizes each hidden layer over the batch.</summary>
    /// <value>Defaults to false. It needs <see cref="DeepHiddenDimensions"/>.</value>
    public bool UseDeepBatchNorm { get; set; }

    /// <summary>Gets or sets how much of its running statistics that batch norm keeps per step.</summary>
    /// <value>Defaults to 0.995. It has no effect without <see cref="UseDeepBatchNorm"/>.</value>
    public double DeepBatchNormDecay { get; set; } = 0.995;

    /// <summary>Gets or sets the learning rate of the default Adam optimizer.</summary>
    /// <value>Defaults to 0.001.</value>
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
