using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Semantic;

/// <summary>
/// Configuration options for the DiffSeg semantic segmentation model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DiffSeg options inherit from NeuralNetworkOptions, which provides
/// a Seed property for reproducibility. DiffSeg produces unsupervised segmentation by merging
/// self-attention maps from a diffusion model, requiring no training labels at all. The size defaults are the
/// reference's: the Stable Diffusion v1.4 VAE and U-Net at 512x512, timestep 300, a 16x16 anchor grid, KL thresholds
/// 0.9, 0.9, 0.9 and k-means refinement. <see cref="SegmentationModelOptions.NumClasses"/> is the most merged maps
/// reported.
/// </para>
/// </remarks>
public class DiffSegOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public DiffSegOptions()
    {
        NumClasses = 150;
        DropRate = 0.1;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public DiffSegOptions(DiffSegOptions other)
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
        ImageSize = other.ImageSize;
        VaeBaseChannels = other.VaeBaseChannels;
        BaseChannels = other.BaseChannels;
        ChannelMultipliers = other.ChannelMultipliers.ToArray();
        AttentionHeadCount = other.AttentionHeadCount;
        ContextDimension = other.ContextDimension;
        Timestep = other.Timestep;
        KlThresholds = other.KlThresholds.ToArray();
        AnchorsPerSide = other.AnchorsPerSide;
        Refine = other.Refine;
    }

    /// <summary>Gets or sets the side images are resized to before the VAE. Default: 512.</summary>
    public int ImageSize { get; set; } = 512;

    /// <summary>Gets or sets the VAE encoder's base width (multipliers 1, 2, 4, 4). Default: 128.</summary>
    public int VaeBaseChannels { get; set; } = 128;

    /// <summary>Gets or sets the U-Net's first-level width. Default: 320 (SD v1.4).</summary>
    public int BaseChannels { get; set; } = 320;

    /// <summary>
    /// Gets or sets the U-Net levels' width multipliers; every level but the last holds transformers. Default:
    /// [1, 2, 4, 4] (SD v1.4).
    /// </summary>
    public int[] ChannelMultipliers { get; set; } = [1, 2, 4, 4];

    /// <summary>Gets or sets the attention heads of every transformer. Default: 8 (SD v1.4).</summary>
    public int AttentionHeadCount { get; set; } = 8;

    /// <summary>Gets or sets the cross-attention (text) width. Default: 768 (CLIP ViT-L/14).</summary>
    public int ContextDimension { get; set; } = 768;

    /// <summary>Gets or sets the timestep the U-Net is run at. Default: 300.</summary>
    public int Timestep { get; set; } = 300;

    /// <summary>
    /// Gets or sets the symmetric-KL thresholds of the merging iterations, one per iteration. Default: [0.9, 0.9, 0.9].
    /// </summary>
    public double[] KlThresholds { get; set; } = [0.9, 0.9, 0.9];

    /// <summary>Gets or sets the anchor points per side of the first merging iteration's grid. Default: 16.</summary>
    public int AnchorsPerSide { get; set; } = 16;

    /// <summary>Gets or sets whether the merged maps are refined by k-means. Default: true.</summary>
    public bool Refine { get; set; } = true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when the network or merging
    /// settings are not positive.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (ChannelMultipliers is null || KlThresholds is null)
            throw new ArgumentException("ChannelMultipliers and KlThresholds are required.");
        if (ChannelMultipliers.Length < 2 || ChannelMultipliers.Any(m => m <= 0))
            throw new ArgumentException("DiffSeg's U-Net needs at least two levels with positive width multipliers.", nameof(ChannelMultipliers));
        if (ImageSize <= 0 || VaeBaseChannels <= 0 || BaseChannels <= 0 || AttentionHeadCount <= 0 || ContextDimension <= 0
            || AnchorsPerSide <= 0 || KlThresholds.Length == 0 || KlThresholds.Any(t => !(t > 0) || double.IsInfinity(t)))
            throw new ArgumentException("DiffSeg's sizes and merging settings must be positive and finite.");
        if (Timestep < 0 || Timestep > 999)
            throw new ArgumentOutOfRangeException(nameof(Timestep), "The timestep must lie in [0, 999].");
        // The checks the native network's construction enforces, so an inconsistent size fails here with the option's name.
        foreach (int multiplier in ChannelMultipliers)
        {
            long width = (long)BaseChannels * multiplier;
            if (width % 32 != 0)
                throw new ArgumentException("Every U-Net width (BaseChannels x multiplier) must be a multiple of 32 (GroupNorm).", nameof(ChannelMultipliers));
            if (width % AttentionHeadCount != 0)
                throw new ArgumentException("Every U-Net width (BaseChannels x multiplier) must divide by AttentionHeadCount.", nameof(AttentionHeadCount));
        }
        if (VaeBaseChannels % 32 != 0)
            throw new ArgumentException("The VAE width must be a multiple of 32 (GroupNorm).", nameof(VaeBaseChannels));
        // The SD VAE halves the side three times; each U-Net level after the first halves it again.
        long stride = 8L << (ChannelMultipliers.Length - 1);
        if (ImageSize % stride != 0)
            throw new ArgumentException($"ImageSize must be a multiple of {stride} (the VAE and U-Net strides).", nameof(ImageSize));
    }
}
