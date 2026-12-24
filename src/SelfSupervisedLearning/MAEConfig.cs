using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Settings of <see cref="MAE{T}"/>. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> MAE hides most patches of an image and lets a small second network, the decoder, draw them again.
/// The decoder is only used during pretraining.</para>
/// </remarks>
public class MAEConfig
{
    /// <summary>Gets or sets the share of patches that are hidden. Default: 0.75.</summary>
    public double? MaskRatio { get; set; }

    /// <summary>Gets or sets the width of the decoder's tokens. Default: 512.</summary>
    public int? DecoderEmbedDimension { get; set; }

    /// <summary>Gets or sets the number of decoder blocks. Default: 8.</summary>
    public int? DecoderDepth { get; set; }

    /// <summary>Gets or sets the number of attention heads of the decoder. Default: 16.</summary>
    public int? DecoderNumHeads { get; set; }

    /// <summary>Gets or sets the width of the decoder's feed-forward network as a multiple of its tokens. Default: 4.</summary>
    public double? DecoderFeedForwardRatio { get; set; }

    /// <summary>
    /// Gets or sets whether the decoder predicts every patch scaled to mean 0 and variance 1, which gave the paper's best
    /// results. Default: true.
    /// </summary>
    public bool? NormalizeTarget { get; set; }

    /// <summary>Gets these settings as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (MaskRatio.HasValue) config["maskRatio"] = MaskRatio.Value;
        if (DecoderEmbedDimension.HasValue) config["decoderEmbedDimension"] = DecoderEmbedDimension.Value;
        if (DecoderDepth.HasValue) config["decoderDepth"] = DecoderDepth.Value;
        if (DecoderNumHeads.HasValue) config["decoderNumHeads"] = DecoderNumHeads.Value;
        if (DecoderFeedForwardRatio.HasValue) config["decoderFeedForwardRatio"] = DecoderFeedForwardRatio.Value;
        if (NormalizeTarget.HasValue) config["normalizeTarget"] = NormalizeTarget.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public MAEConfig Clone() => (MAEConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range or two values do not fit together.</summary>
    public void Validate()
    {
        if (MaskRatio is { } ratio && !(ratio > 0 && ratio < 1))
            throw new ArgumentOutOfRangeException(nameof(MaskRatio), ratio, "The mask ratio must lie between 0 and 1.");
        int width = DecoderEmbedDimension ?? 512, heads = DecoderNumHeads ?? 16;
        Guard.Positive(width);
        Guard.Positive(heads);
        Guard.Positive(DecoderDepth ?? 8);
        Guard.Positive(DecoderFeedForwardRatio ?? 4);
        if (width % heads != 0 || width % 4 != 0)
            throw new ArgumentException($"The decoder width {width} must divide by 4 and by its {heads} heads.", nameof(DecoderEmbedDimension));
    }
}
