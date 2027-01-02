using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// Configuration options for ODISE diffusion-based panoptic segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the ODISE model. Default values are the paper's configuration: Stable Diffusion v1.3 at 512x512, the CLIP ViT-L/14-336 implicit captioner, 512-wide feature projections and Mask2Former's decoders with 100 queries.</para>
/// </remarks>
public class ODISESegmentationOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public ODISESegmentationOptions()
    {
        NumClasses = 133;
        DropRate = 0;    // Mask2Former's DROPOUT; the diffusion and CLIP models are frozen
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public ODISESegmentationOptions(ODISESegmentationOptions other)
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
        ClassNames = other.ClassNames?.ToArray();
        VaeBaseChannels = other.VaeBaseChannels;
        VaeChannelMultipliers = (int[])other.VaeChannelMultipliers.Clone();
        UNetBaseChannels = other.UNetBaseChannels;
        UNetChannelMultipliers = (int[])other.UNetChannelMultipliers.Clone();
        UNetAttentionHeads = other.UNetAttentionHeads;
        ContextDimension = other.ContextDimension;
        DiffusionTimestep = other.DiffusionTimestep;
        ClipImageSize = other.ClipImageSize;
        ClipPatchSize = other.ClipPatchSize;
        ClipHiddenDimension = other.ClipHiddenDimension;
        ClipLayers = other.ClipLayers;
        ClipHeads = other.ClipHeads;
        ClipIntermediateDimension = other.ClipIntermediateDimension;
        ClipEmbeddingDimension = other.ClipEmbeddingDimension;
        ProjectionDimension = other.ProjectionDimension;
        HiddenDimension = other.HiddenDimension;
        NumQueries = other.NumQueries;
        DecoderLayers = other.DecoderLayers;
        DecoderFeedForwardDimension = other.DecoderFeedForwardDimension;
        PixelDecoderLayers = other.PixelDecoderLayers;
        PixelDecoderFeedForwardDimension = other.PixelDecoderFeedForwardDimension;
    }

    /// <summary>Gets or sets the class names a supplied text encoder embeds (one per class), or null for "class 0" to
    /// "class N-1". Unused without a text encoder.</summary>
    public string[]? ClassNames { get; set; }

    /// <summary>The side the diffusion backbone reads (ODISE: 512x512).</summary>
    public int ImageSize { get; set; } = 512;

    /// <summary>The Stable Diffusion VAE's base width (SD v1: 128).</summary>
    public int VaeBaseChannels { get; set; } = 128;

    /// <summary>The VAE's per-level width multipliers (SD v1: 1-2-4-4).</summary>
    public int[] VaeChannelMultipliers { get; set; } = [1, 2, 4, 4];

    /// <summary>The Stable Diffusion U-Net's base width (SD v1: 320).</summary>
    public int UNetBaseChannels { get; set; } = 320;

    /// <summary>The U-Net's per-level width multipliers (SD v1: 1-2-4-4).</summary>
    public int[] UNetChannelMultipliers { get; set; } = [1, 2, 4, 4];

    /// <summary>The U-Net's attention heads (SD v1: 8).</summary>
    public int UNetAttentionHeads { get; set; } = 8;

    /// <summary>The U-Net's text-context width, SD's CLIP text width (SD v1: 768).</summary>
    public int ContextDimension { get; set; } = 768;

    /// <summary>The diffusion step the latent is noised to before the U-Net (ODISE: 0).</summary>
    public int DiffusionTimestep { get; set; } = 0;

    /// <summary>The implicit captioner's CLIP image side (ViT-L/14-336: 336).</summary>
    public int ClipImageSize { get; set; } = 336;

    /// <summary>The CLIP patch side (ViT-L/14: 14).</summary>
    public int ClipPatchSize { get; set; } = 14;

    /// <summary>The CLIP vision width (ViT-L: 1024).</summary>
    public int ClipHiddenDimension { get; set; } = 1024;

    /// <summary>The CLIP vision depth (ViT-L: 24).</summary>
    public int ClipLayers { get; set; } = 24;

    /// <summary>The CLIP vision heads (ViT-L: 16).</summary>
    public int ClipHeads { get; set; } = 16;

    /// <summary>The CLIP vision MLP width (ViT-L: 4096).</summary>
    public int ClipIntermediateDimension { get; set; } = 4096;

    /// <summary>CLIP's joint image-text embedding width (ViT-L/14: 768).</summary>
    public int ClipEmbeddingDimension { get; set; } = 768;

    /// <summary>The width every diffusion feature is projected to (ODISE: 512).</summary>
    public int ProjectionDimension { get; set; } = 512;

    /// <summary>The pixel and transformer decoders' width (Mask2Former: 256).</summary>
    public int HiddenDimension { get; set; } = 256;

    /// <summary>The mask queries (ODISE: 100).</summary>
    public int NumQueries { get; set; } = 100;

    /// <summary>The masked-attention decoder layers (Mask2Former: 9).</summary>
    public int DecoderLayers { get; set; } = 9;

    /// <summary>The transformer decoder's FFN width (Mask2Former: 2048).</summary>
    public int DecoderFeedForwardDimension { get; set; } = 2048;

    /// <summary>The pixel decoder's deformable encoder layers (Mask2Former: 6).</summary>
    public int PixelDecoderLayers { get; set; } = 6;

    /// <summary>The pixel decoder's FFN width (Mask2Former: 1024).</summary>
    public int PixelDecoderFeedForwardDimension { get; set; } = 1024;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not 0 (ODISE applies no dropout), or when an architecture setting
    /// cannot build the network (a non-positive width, depth or size; a missing multiplier array or fewer than two
    /// levels; a width that does not split into its attention heads; an image side the strides do not divide).
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (double.IsNaN(MaxGradNorm) || double.IsInfinity(MaxGradNorm))
            throw new ArgumentOutOfRangeException(nameof(MaxGradNorm), "MaxGradNorm must be finite.");
        if (DropRate != 0)
            throw new ArgumentException("ODISE applies no dropout: DropRate must be 0.", nameof(DropRate));
        if (ImageSize <= 0 || VaeBaseChannels <= 0 || UNetBaseChannels <= 0 || UNetAttentionHeads <= 0 || ContextDimension <= 0
            || ClipImageSize <= 0 || ClipPatchSize <= 0 || ClipHiddenDimension <= 0 || ClipLayers <= 0 || ClipHeads <= 0
            || ClipIntermediateDimension <= 0 || ClipEmbeddingDimension <= 0 || ProjectionDimension <= 0 || HiddenDimension <= 0
            || NumQueries <= 0 || DecoderLayers <= 0 || DecoderFeedForwardDimension <= 0 || PixelDecoderLayers <= 0
            || PixelDecoderFeedForwardDimension <= 0)
            throw new ArgumentException("Every ODISE width, depth, head count and size must be positive.");
        if (VaeChannelMultipliers is null || VaeChannelMultipliers.Length < 2 || VaeChannelMultipliers.Any(m => m <= 0))
            throw new ArgumentException("VaeChannelMultipliers needs at least two positive levels.", nameof(VaeChannelMultipliers));
        if (UNetChannelMultipliers is null || UNetChannelMultipliers.Length < 2 || UNetChannelMultipliers.Any(m => m <= 0))
            throw new ArgumentException("UNetChannelMultipliers needs at least two positive levels.", nameof(UNetChannelMultipliers));
        if (DiffusionTimestep < 0 || DiffusionTimestep > 999)
            throw new ArgumentException("DiffusionTimestep must lie in [0, 999].", nameof(DiffusionTimestep));
        if (ClipImageSize % ClipPatchSize != 0)
            throw new ArgumentException("ClipImageSize must divide by ClipPatchSize.", nameof(ClipPatchSize));
        if (ClipHiddenDimension % ClipHeads != 0)
            throw new ArgumentException("ClipHiddenDimension must divide into ClipHeads heads.", nameof(ClipHeads));
        if (UNetChannelMultipliers.Any(m => UNetBaseChannels * m % UNetAttentionHeads != 0))
            throw new ArgumentException("Every U-Net level width must divide into UNetAttentionHeads heads.", nameof(UNetAttentionHeads));
        long stride = (1L << (VaeChannelMultipliers.Length - 1)) << (UNetChannelMultipliers.Length - 1);
        if (stride > int.MaxValue || ImageSize % stride != 0)
            throw new ArgumentException("ImageSize must divide by the VAE stride times the U-Net stride.", nameof(ImageSize));
    }
}
