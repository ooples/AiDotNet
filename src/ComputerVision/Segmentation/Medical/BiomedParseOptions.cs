using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for BiomedParse biomedical foundation segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the BiomedParse model. Default values follow the original paper settings.</para>
/// </remarks>
public class BiomedParseOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public BiomedParseOptions()
    {
        NumClasses = 1;
        DropRate = 0.1;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public BiomedParseOptions(BiomedParseOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ChannelDimensions = other.ChannelDimensions?.ToArray();
        StageDepths = other.StageDepths?.ToArray();
        DecoderDimension = other.DecoderDimension;
        FocalLevels = other.FocalLevels;
        NumQueries = other.NumQueries;
        DecoderLayers = other.DecoderLayers;
        PixelDecoderLayers = other.PixelDecoderLayers;
        AttentionHeads = other.AttentionHeads;
        FeedForwardDimension = other.FeedForwardDimension;
        ClassNames = other.ClassNames?.ToArray();
    }

    /// <summary>Gets or sets custom four-stage Focal channel widths, or null for Focal-L's 192, 384, 768,
    /// 1536.</summary>
    public int[]? ChannelDimensions { get; set; }

    /// <summary>Gets or sets custom four-stage Focal block depths, or null for Focal-L's 2, 2, 18, 2.</summary>
    public int[]? StageDepths { get; set; }

    /// <summary>Gets or sets the pixel decoder, mask, query and joint width, or null for the reference's 512.</summary>
    public int? DecoderDimension { get; set; }

    /// <summary>Gets or sets the focal levels in every backbone stage, or null for the variant's (3 for Focal-T, 4 for
    /// Focal-L).</summary>
    public int? FocalLevels { get; set; }

    /// <summary>Gets or sets the number of learnable object queries, or null for the reference's 101.</summary>
    public int? NumQueries { get; set; }

    /// <summary>Gets or sets the number of decoder layers, or null for the reference's 9 (<c>DEC_LAYERS</c> 10 minus the
    /// learnable-query prediction).</summary>
    public int? DecoderLayers { get; set; }

    /// <summary>Gets or sets the pixel decoder's transformer encoder layers, or null for the reference's 6.</summary>
    public int? PixelDecoderLayers { get; set; }

    /// <summary>Gets or sets the attention heads of the pixel decoder and decoder, or null for the reference's 8.</summary>
    public int? AttentionHeads { get; set; }

    /// <summary>Gets or sets the feed-forward width of the pixel decoder and decoder, or null for the reference's 2048.</summary>
    public int? FeedForwardDimension { get; set; }

    /// <summary>Gets or sets the class names a supplied text encoder embeds (one per class), or null for "class 0" to
    /// "class N-1". Unused without a text encoder.</summary>
    public string[]? ClassNames { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1).
    /// </exception>
    public void Validate() => ValidateSegmentationCore();
}
