namespace AiDotNet.Models.Options;

/// <summary>Architecture and training settings of DETR (Carion et al. 2020).</summary>
/// <remarks>
/// <para>A setting left null takes the value of the authors' code (facebookresearch/detr, <c>main.py</c>). Their weights load
/// only into a model whose dimensions, layers and queries are those.</para>
/// <para><see cref="ModelSize.Medium"/> is the published ResNet-50 model and <see cref="ModelSize.Large"/> the ResNet-101 one.
/// The other sizes were never published, so they need <see cref="HiddenDimension"/>, <see cref="AttentionHeads"/>,
/// <see cref="EncoderLayers"/>, <see cref="DecoderLayers"/>, <see cref="FeedForwardDimension"/> and <see cref="Queries"/>.</para>
/// <para><b>For Beginners:</b> DETR looks at the whole picture at once and answers with a fixed number of guesses, called
/// queries. More layers and a larger hidden dimension make it slower and able to learn more; the defaults suit photographs
/// with fewer than 100 objects.</para>
/// </remarks>
public sealed class DetrOptions
{
    /// <summary>Creates the options with every setting left to its published value.</summary>
    public DetrOptions()
    {
    }

    /// <summary>Copies every setting, null ones included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DetrOptions(DetrOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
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

    /// <summary>
    /// Width of the transformer. It must be divisible by <see cref="AttentionHeads"/>, and by 4 (by 2 with
    /// <see cref="LearnedPositionEmbedding"/>), because rows and columns share the position code. Null: 256.
    /// </summary>
    public int? HiddenDimension { get; set; }

    /// <summary>Attention heads of every attention block. Null: 8.</summary>
    public int? AttentionHeads { get; set; }

    /// <summary>Encoder layers; 0 passes the projected image features straight to the decoder. Null: 6.</summary>
    public int? EncoderLayers { get; set; }

    /// <summary>Decoder layers. Null: 6.</summary>
    public int? DecoderLayers { get; set; }

    /// <summary>Width of the feed-forward blocks. Null: 2048.</summary>
    public int? FeedForwardDimension { get; set; }

    /// <summary>
    /// Object queries: the most objects the model can find in one image, and the most targets one training image may have.
    /// Null: 100.
    /// </summary>
    public int? Queries { get; set; }

    /// <summary>Share of the transformer's activations dropped while training, from 0 to below 1. Null: 0.1.</summary>
    public double? Dropout { get; set; }

    /// <summary>Whether each block normalizes its input instead of its output. Null: no.</summary>
    public bool? PreNorm { get; set; }

    /// <summary>
    /// Whether the position code is learned, for up to 50 rows and columns of features, instead of made of fixed sines.
    /// Null: no.
    /// </summary>
    public bool? LearnedPositionEmbedding { get; set; }

    /// <summary>Whether every decoder layer is trained with the full loss, not only the last. Null: yes.</summary>
    public bool? AuxiliaryLosses { get; set; }

    /// <summary>Learning rate of the backbone; 0 keeps it fixed. Null: 1e-5.</summary>
    public double? BackboneLearningRate { get; set; }

    /// <summary>Largest norm of the gradient over all parameters; 0 does not limit it. Null: 0.1.</summary>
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
