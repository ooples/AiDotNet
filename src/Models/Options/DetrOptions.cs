namespace AiDotNet.Models.Options;

/// <summary>Architecture and training settings of the DEtection TRansformer (DETR).</summary>
/// <remarks>
/// <para><b>Reference:</b> Carion et al., <i>End-to-End Object Detection with Transformers</i> (ECCV 2020).
/// Unset values follow the authors' implementation (<c>facebookresearch/detr</c>, <c>main.py</c>).
/// The dimensions, layer counts and queries must match the weights you load.</para>
/// <para><see cref="ModelSize.Medium"/> uses the published ResNet-50 backbone and <see cref="ModelSize.Large"/>
/// uses ResNet-101. Other sizes require explicit <see cref="HiddenDimension"/>, <see cref="AttentionHeads"/>,
/// <see cref="EncoderLayers"/>, <see cref="DecoderLayers"/>, <see cref="FeedForwardDimension"/> and
/// <see cref="Queries"/> values.</para>
/// <para><see cref="ModelOptions.Seed"/> overrides the detector seed for weight initialization only.
/// Leave it unset to use the detector seed.</para>
/// <para><b>For Beginners:</b> DETR looks at the whole picture and predicts a fixed set of possible objects.
/// It learns which predictions to leave empty. The defaults suit photographs with up to 100 objects.</para>
/// </remarks>
public sealed class DetrOptions : ModelOptions
{
    /// <summary>Creates DETR options with all overrides unset.</summary>
    public DetrOptions() { }

    /// <summary>Copies the seed and all overrides, preserving unset values.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DetrOptions(DetrOptions other) : base(other)
    {
        HiddenDimension = other.HiddenDimension;
        AttentionHeads = other.AttentionHeads;
        EncoderLayers = other.EncoderLayers;
        DecoderLayers = other.DecoderLayers;
        FeedForwardDimension = other.FeedForwardDimension;
        Queries = other.Queries;
        Dropout = other.Dropout;
        PreNorm = other.PreNorm;
        LearnedPositionEmbedding = other.LearnedPositionEmbedding;
        AuxiliaryLosses = other.AuxiliaryLosses;
        BackboneLearningRate = other.BackboneLearningRate;
        MaxGradientNorm = other.MaxGradientNorm;
    }

    /// <summary>Gets or sets the number of features at each transformer position.</summary>
    /// <value>A positive multiple of <see cref="AttentionHeads"/> and 4 (2 with learned positions), or
    /// <see langword="null"/> for 256.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A wider transformer can represent more detail. Attention heads and the row and
    /// column position codes must divide that width evenly.</para>
    /// </remarks>
    public int? HiddenDimension { get; set; }

    /// <summary>Gets or sets the number of attention heads in each attention block.</summary>
    /// <value>A positive divisor of <see cref="HiddenDimension"/>, or <see langword="null"/> for 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head can focus on a different part of the picture. Adding heads divides
    /// the same features among more heads.</para>
    /// </remarks>
    public int? AttentionHeads { get; set; }

    /// <summary>Gets or sets the number of transformer encoder layers.</summary>
    /// <value>A nonnegative count, or <see langword="null"/> for 6.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each layer combines information from different areas. Zero sends the projected
    /// image features straight to the decoder.</para>
    /// </remarks>
    public int? EncoderLayers { get; set; }

    /// <summary>Gets or sets the number of transformer decoder layers.</summary>
    /// <value>A positive count, or <see langword="null"/> for 6.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each layer refines the object predictions. More layers give the model more
    /// chances to refine each box and cost more time.</para>
    /// </remarks>
    public int? DecoderLayers { get; set; }

    /// <summary>Gets or sets the intermediate width of each feed-forward block.</summary>
    /// <value>A positive number of features, or <see langword="null"/> for 2048.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each block transforms one position at a time. A larger intermediate layer uses
    /// more memory to learn more complex patterns.</para>
    /// </remarks>
    public int? FeedForwardDimension { get; set; }

    /// <summary>Gets or sets the number of learned object queries per image.</summary>
    /// <value>A positive count, or <see langword="null"/> for 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each query can predict one object. Set this at least as high as the largest
    /// number of objects in any training image.</para>
    /// </remarks>
    public int? Queries { get; set; }

    /// <summary>Gets or sets the fraction of transformer activations dropped during training.</summary>
    /// <value>A probability from 0 inclusive to 1 exclusive, or <see langword="null"/> for 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Dropping a random fraction of activations can help the model generalize beyond
    /// its training images. Zero disables dropout.</para>
    /// </remarks>
    public double? Dropout { get; set; }

    /// <summary>Gets or sets whether each transformer block normalizes its input.</summary>
    /// <value><see langword="true"/> for input normalization, <see langword="false"/> for output normalization, or
    /// <see langword="null"/> for output normalization.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Normalization keeps features on similar scales. Match the location of this step
    /// to the model whose weights you load.</para>
    /// </remarks>
    public bool? PreNorm { get; set; }

    /// <summary>Gets or sets whether the position codes are learned during training.</summary>
    /// <value><see langword="true"/> for learned codes, <see langword="false"/> for fixed sine and cosine codes,
    /// or <see langword="null"/> for fixed codes.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Position codes tell the model where each feature came from. The learned tables
    /// support up to 50 feature rows and 50 columns.</para>
    /// </remarks>
    public bool? LearnedPositionEmbedding { get; set; }

    /// <summary>Gets or sets whether intermediate decoder predictions contribute to the training loss.</summary>
    /// <value><see langword="true"/> for every decoder layer, <see langword="false"/> for the last layer only, or
    /// <see langword="null"/> for every layer.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Scoring intermediate guesses gives the early layers direct feedback while the
    /// detector learns.</para>
    /// </remarks>
    public bool? AuxiliaryLosses { get; set; }

    /// <summary>Gets or sets the learning rate of the image feature extractor.</summary>
    /// <value>A finite nonnegative rate, or <see langword="null"/> for 0.00001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A small rate preserves much of what the backbone learned on other images. Zero
    /// freezes the backbone.</para>
    /// </remarks>
    public double? BackboneLearningRate { get; set; }

    /// <summary>Gets or sets the maximum combined gradient norm across all parameters.</summary>
    /// <value>A finite nonnegative limit, or <see langword="null"/> for 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Clipping scales down unusually large gradients together to stabilize training.
    /// Zero disables clipping.</para>
    /// </remarks>
    public double? MaxGradientNorm { get; set; }

    /// <summary>Checks the settings, with the published value in place of each that is null.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    /// <exception cref="ArgumentException">Two settings do not fit together.</exception>
    public void Validate()
    {
        RequireAtLeast(HiddenDimension, 1, nameof(HiddenDimension));
        RequireAtLeast(AttentionHeads, 1, nameof(AttentionHeads));
        RequireAtLeast(EncoderLayers, 0, nameof(EncoderLayers));
        RequireAtLeast(DecoderLayers, 1, nameof(DecoderLayers));
        RequireAtLeast(FeedForwardDimension, 1, nameof(FeedForwardDimension));
        RequireAtLeast(Queries, 1, nameof(Queries));
        if (Dropout is { } dropout && !(dropout >= 0 && dropout < 1))
            throw new ArgumentOutOfRangeException(nameof(Dropout), dropout, "Dropout must be at least 0 and below 1.");
        RequireFiniteNonnegative(BackboneLearningRate, nameof(BackboneLearningRate));
        RequireFiniteNonnegative(MaxGradientNorm, nameof(MaxGradientNorm));

        int width = HiddenDimension ?? 256;
        int heads = AttentionHeads ?? 8;
        if (width % heads != 0)
            throw new ArgumentException($"HiddenDimension ({width}) must be divisible by AttentionHeads ({heads}).", nameof(HiddenDimension));
        int parts = LearnedPositionEmbedding == true ? 2 : 4;
        if (width % parts != 0)
            throw new ArgumentException($"HiddenDimension ({width}) must be divisible by {parts} for the position code.", nameof(HiddenDimension));
    }

    private static void RequireAtLeast(int? value, int minimum, string name)
    {
        if (value < minimum) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least {minimum}.");
    }

    private static void RequireFiniteNonnegative(double? value, string name)
    {
        if (value is { } number && !(number >= 0 && number <= double.MaxValue))
            throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and not negative.");
    }
}
