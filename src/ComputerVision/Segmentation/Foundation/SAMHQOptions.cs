using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the SAM-HQ (High-Quality Segment Anything) model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SAM-HQ extends SAM with a High-Quality output token for significantly
/// better mask boundaries. The defaults build the official HQ-SAM ViT-L (SysCV/sam-hq <c>build_sam_hq_vit_l</c>), the
/// model the paper's main results use.
/// </para>
/// </remarks>
public class SAMHQOptions : SegmentationModelOptions, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SAMHQOptions()
    {
        // HQ-SAM predicts one class-agnostic mask (plus its IoU score) per prompt; the class count is fixed at one, so
        // NumClasses has no other valid value and Validate rejects any other (the option is not a model knob).
        NumClasses = 1;
        DropRate = 0;       // SAM's ViT encoder and HQ-SAM's mask decoder apply no dropout
        ModelSize = SAMHQModelSize.ViTLarge;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SAMHQOptions(SAMHQOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        EncoderDim = other.EncoderDim;
        EncoderDepth = other.EncoderDepth;
        EncoderHeads = other.EncoderHeads;
        GlobalAttentionBlocks = other.GlobalAttentionBlocks is null ? null : (int[])other.GlobalAttentionBlocks.Clone();
        MaskFocalWeight = other.MaskFocalWeight;
        MaskDiceWeight = other.MaskDiceWeight;
        FocalGamma = other.FocalGamma;
        FocalAlpha = other.FocalAlpha;
    }

    /// <summary>The ViT width; null takes <see cref="ModelSize"/>'s (768, 1024, 1280).</summary>
    internal int? EncoderDim { get; set; }

    /// <summary>The ViT's blocks; null takes <see cref="ModelSize"/>'s (12, 24, 32).</summary>
    internal int? EncoderDepth { get; set; }

    /// <summary>The ViT's attention heads; null takes <see cref="ModelSize"/>'s (12, 16, 16).</summary>
    internal int? EncoderHeads { get; set; }

    /// <summary>The ViT blocks that attend globally (the first is HQ-SAM's early feature); null takes
    /// <see cref="ModelSize"/>'s.</summary>
    internal int[]? GlobalAttentionBlocks { get; set; }

    /// <summary>The focal-loss weight of SAM's mask objective (20, SAM's focal:dice ratio of 20:1).</summary>
    internal double MaskFocalWeight { get; set; } = 20.0;

    /// <summary>The dice-loss weight of SAM's mask objective (1).</summary>
    internal double MaskDiceWeight { get; set; } = 1.0;

    /// <summary>The focal loss's focusing exponent γ (2).</summary>
    internal double FocalGamma { get; set; } = 2.0;

    /// <summary>The focal loss's class balance α (0.25).</summary>
    internal double FocalAlpha { get; set; } = 0.25;

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>SAMHQModelSize.ViTLarge</c> (the paper's main model).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Most of these models were published in several sizes that
    /// trade accuracy against speed and memory. Picking a variant selects the widths and
    /// depths the paper reports for it; it is not a hint, it changes the network that gets
    /// built.
    /// </para>
    /// <para>
    /// Declared here rather than on <see cref="SegmentationModelOptions"/> because each
    /// model names its own variants with its own enum, so there is no shared type to
    /// declare.
    /// </para>
    /// </remarks>
    public SAMHQModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not 1 (HQ-SAM predicts class-agnostic masks for a
    /// prompt), when <see cref="SegmentationModelOptions.DropRate"/> is not 0 (HQ-SAM has no dropout), or an encoder or loss
    /// setting is out of range.
    /// </exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("HQ-SAM predicts class-agnostic masks for a prompt: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException("HQ-SAM's encoder and decoder apply no dropout: DropRate must be 0.", nameof(DropRate));
        if (EncoderDim is <= 0 || EncoderDepth is <= 0 || EncoderHeads is <= 0)
            throw new ArgumentException("EncoderDim, EncoderDepth and EncoderHeads must be positive.");
        if (GlobalAttentionBlocks is { Length: 0 })
            throw new ArgumentException("HQ-SAM reads the first global-attention block: GlobalAttentionBlocks needs one.", nameof(GlobalAttentionBlocks));
        if (!Finite(MaskFocalWeight) || !Finite(MaskDiceWeight) || MaskFocalWeight < 0 || MaskDiceWeight < 0 || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be finite, non-negative and not both zero.");
        if (!Finite(FocalGamma) || FocalGamma < 0) throw new ArgumentException("FocalGamma must be finite and non-negative.", nameof(FocalGamma));
        if (!Finite(FocalAlpha) || FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
    }

    private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>Carries the internal overrides (ViT width, depth, heads, global-attention blocks and the mask loss), which
    /// the property-based options copy does not see: without them a clone rebuilt the preset ViT.</summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        var copy = (SAMHQOptions)source;
        EncoderDim = copy.EncoderDim;
        EncoderDepth = copy.EncoderDepth;
        EncoderHeads = copy.EncoderHeads;
        GlobalAttentionBlocks = copy.GlobalAttentionBlocks is null ? null : (int[])copy.GlobalAttentionBlocks.Clone();
        MaskFocalWeight = copy.MaskFocalWeight;
        MaskDiceWeight = copy.MaskDiceWeight;
        FocalGamma = copy.FocalGamma;
        FocalAlpha = copy.FocalAlpha;
    }
}
