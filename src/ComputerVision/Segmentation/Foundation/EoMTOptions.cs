using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the EoMT (Encoder-only Mask Transformer) model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> EoMT removes the pixel and transformer decoders used by Mask2Former,
/// placing mask queries directly inside a plain ViT (DINOv2). This yields 4.4x faster inference.
/// The values here are the ones the paper publishes, so you can use the model without setting
/// anything: the paper's main model (tue-mps/eomt <c>configs/dinov2/coco/panoptic/eomt_large_640.yaml</c>), a DINOv2
/// ViT-L/16 with 200 queries in its last 4 blocks, for COCO panoptic's 133 classes at 640×640.
/// </para>
/// </remarks>
public class EoMTOptions : PanopticSegmentationOptions, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance carrying EoMT's published defaults.
    /// </summary>
    public EoMTOptions()
    {
        NumClasses = 133;   // COCO panoptic
        NumQueries = 200;
        DropRate = 0;       // the official encoder (a timm DINOv2 ViT) is built without dropout or drop path
        ModelSize = EoMTModelSize.Large;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public EoMTOptions(EoMTOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        NumClasses = other.NumClasses;
        NumQueries = other.NumQueries;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        EmbedDim = other.EmbedDim;
        Depth = other.Depth;
        Heads = other.Heads;
        QueryBlocks = other.QueryBlocks;
        ArchitectureScale = other.ArchitectureScale;
        AttentionMaskAnnealingStartSteps = other.AttentionMaskAnnealingStartSteps is null ? null : (int[])other.AttentionMaskAnnealingStartSteps.Clone();
        AttentionMaskAnnealingEndSteps = other.AttentionMaskAnnealingEndSteps is null ? null : (int[])other.AttentionMaskAnnealingEndSteps.Clone();
        AnnealingPower = other.AnnealingPower;
        ObjectMaskThreshold = other.ObjectMaskThreshold;
        OverlapThreshold = other.OverlapThreshold;
    }

    /// <summary>The ViT width; null takes <see cref="ModelSize"/>'s (DINOv2 ViT-S 384, ViT-B 768, ViT-L 1024).</summary>
    internal int? EmbedDim { get; set; }

    /// <summary>The ViT's blocks; null takes <see cref="ModelSize"/>'s (12, 12, 24).</summary>
    internal int? Depth { get; set; }

    /// <summary>The ViT's attention heads; null takes <see cref="ModelSize"/>'s (6, 12, 16).</summary>
    internal int? Heads { get; set; }

    /// <summary>The last blocks that see the queries (L2); null takes <see cref="ModelSize"/>'s (3, 3, 4).</summary>
    internal int? QueryBlocks { get; set; }

    /// <summary>
    /// A proportional reduction of the <see cref="ModelSize"/> configuration (tests): the selected size's paper
    /// configuration is built narrower and shallower, so every size still builds a distinct network. Null builds the
    /// paper size.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.ArchitectureScale? ArchitectureScale { get; set; }

    /// <summary>The training step at which each query block's attention-mask annealing starts; null takes the official
    /// COCO panoptic 640 schedule (ViT-L: 14782, 29564, 44346, 59128; ViT-S/B: 14782, 36955, 59128).</summary>
    internal int[]? AttentionMaskAnnealingStartSteps { get; set; }

    /// <summary>The training step at which each query block's attention mask is fully off; null takes the official
    /// schedule (ViT-L: 29564, 44346, 59128, 73910; ViT-S/B: 29564, 51737, 73910).</summary>
    internal int[]? AttentionMaskAnnealingEndSteps { get; set; }

    /// <summary>The annealing's polynomial power (<c>poly_power</c>, 0.9): the mask probability is
    /// <c>(1 - progress)^power</c>.</summary>
    internal double AnnealingPower { get; set; } = 0.9;

    /// <summary>The panoptic inference's mask-score threshold (<c>mask_thresh</c>, 0.8).</summary>
    internal double ObjectMaskThreshold { get; set; } = 0.8;

    /// <summary>The panoptic inference's overlap threshold (<c>overlap_thresh</c>, 0.8).</summary>
    internal double OverlapThreshold { get; set; } = 0.8;

    /// <summary>
    /// Gets or sets the ViT encoder size variant. Default: <see cref="EoMTModelSize.Large"/> (the paper's main model).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of the underlying vision transformer to use. A
    /// larger one is more accurate and slower.</para>
    /// </remarks>
    public EoMTModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative, or when <see cref="PanopticSegmentationOptions.DropRate"/>
    /// is not 0 (the official encoder has no dropout).
    /// </exception>
    public void Validate()
    {
        ValidateCore();
        ArchitectureScale?.Validate();
        if (DropRate != 0)
            throw new ArgumentException("EoMT's official encoder applies no dropout: DropRate must be 0.", nameof(DropRate));
        if (EmbedDim is <= 0 || Depth is <= 0 || Heads is <= 0 || QueryBlocks is <= 0)
            throw new ArgumentException("EmbedDim, Depth, Heads and QueryBlocks must be positive.");
        if ((AttentionMaskAnnealingStartSteps is null) != (AttentionMaskAnnealingEndSteps is null)
            || (AttentionMaskAnnealingStartSteps is { } start && AttentionMaskAnnealingEndSteps is { } end
                && (start.Length != end.Length || start.Where((s, i) => s < 0 || end[i] <= s).Any())))
            throw new ArgumentException("The annealing schedule needs a start before each end, one pair per query block.");
        if (double.IsNaN(AnnealingPower) || double.IsInfinity(AnnealingPower) || AnnealingPower <= 0)
            throw new ArgumentException("AnnealingPower must be finite and positive.", nameof(AnnealingPower));
        if (!(ObjectMaskThreshold >= 0 && ObjectMaskThreshold <= 1) || !(OverlapThreshold >= 0 && OverlapThreshold <= 1))
            throw new ArgumentException("ObjectMaskThreshold and OverlapThreshold must lie in [0, 1].");
    }

    /// <summary>Carries the internal width and depth overrides, which the property-based options copy does not see: without
    /// them a copied configuration silently fell back to the ModelSize preset (ViT-L, 24 blocks).</summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        var copy = (EoMTOptions)source;
        EmbedDim = copy.EmbedDim;
        Depth = copy.Depth;
        Heads = copy.Heads;
        QueryBlocks = copy.QueryBlocks;
        ArchitectureScale = copy.ArchitectureScale;
    }
}
