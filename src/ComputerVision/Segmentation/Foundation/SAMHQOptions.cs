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
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Ke et al. 2023 (HQ-SAM): authors' training recipe does not apply global gradient norm clipping")]
public class SAMHQOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SAMHQOptions()
    {
        // HQ-SAM predicts one class-agnostic mask (plus its IoU score) per prompt; the class count is fixed at one, so
        // NumClasses has no other valid value and Validate rejects any other (the option is not a model knob).
        NumClasses = 1;
        DropRate = 0;       // SAM's ViT encoder and HQ-SAM's mask decoder apply no dropout
        ModelSize = SAMHQModelSize.ViTLarge;
        // sam-hq's train/train.py steps Adam on the loss without clipping the gradients: 0 is off, a positive value clips
        // the global gradient norm of the trained HQ parameters to it.
        MaxGradNorm = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SAMHQOptions(SAMHQOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        EncoderDim = other.EncoderDim;
        EncoderDepth = other.EncoderDepth;
        EncoderHeads = other.EncoderHeads;
        GlobalAttentionBlocks = other.GlobalAttentionBlocks is null ? null : (int[])other.GlobalAttentionBlocks.Clone();
        EncoderScale = other.EncoderScale;
        MaskFocalWeight = other.MaskFocalWeight;
        MaskDiceWeight = other.MaskDiceWeight;
        FocalGamma = other.FocalGamma;
        FocalAlpha = other.FocalAlpha;
    }

    /// <summary>Gets or sets the ViT's number of blocks; null (the default) takes <see cref="ModelSize"/>'s.</summary>
    /// <value>The number of blocks, or null (the default) for the selected model size's.</value>
    /// <remarks><para><b>For Beginners:</b> More blocks let the encoder look at the picture in more steps, but take longer.</para></remarks>
    public int? EncoderLayerCount { get; set; }

    /// <summary>The ViT width; null takes <see cref="ModelSize"/>'s (768, 1024, 1280).</summary>
    /// <value>Feature width or null for the selected model size.</value>
    /// <remarks><para><b>For Beginners:</b> Wider tokens carry more information per image patch.</para></remarks>
    internal int? EncoderDim { get; set; }

    /// <summary>The ViT's blocks; null takes <see cref="ModelSize"/>'s (12, 24, 32).</summary>
    /// <value>Block count or null for the selected model size.</value>
    /// <remarks><para><b>For Beginners:</b> Each block refines the image representation.</para></remarks>
    internal int? EncoderDepth { get; set; }

    /// <summary>The ViT's attention heads; null takes <see cref="ModelSize"/>'s (12, 16, 16).</summary>
    /// <value>Head count per block or null for the selected model size.</value>
    /// <remarks><para><b>For Beginners:</b> Attention heads can learn different relationships between patches.</para></remarks>
    internal int? EncoderHeads { get; set; }

    /// <summary>The ViT blocks that attend globally (the first is HQ-SAM's early feature); null takes
    /// <see cref="ModelSize"/>'s.</summary>
    /// <value>Zero-based block indices or null for the selected model size.</value>
    /// <remarks><para><b>For Beginners:</b> Global attention lets distant patches exchange information.</para></remarks>
    internal int[]? GlobalAttentionBlocks { get; set; }

    /// <summary>The selected size's ViT scaled down in proportion (width and depth divisors, heads kept), before
    /// <see cref="EncoderDim"/>, <see cref="EncoderDepth"/> and the encoder layer count apply; null builds it full size.</summary>
    /// <value>Width and depth divisors or null for full size.</value>
    /// <remarks><para><b>For Beginners:</b> Larger divisors build a smaller encoder that needs less memory.</para></remarks>
    internal (int Width, int Depth)? EncoderScale { get; set; }

    /// <summary>The weight of the mask objective's focal term: 2, so that with <see cref="FocalGamma"/> 0 and
    /// <see cref="FocalAlpha"/> 0.5 it is exactly the binary cross-entropy of sam-hq's <c>loss_masks</c>
    /// (train/utils/loss_mask.py, <c>sigmoid_ce_loss</c> + <c>dice_loss</c>, summed 1:1 in train/train.py).</summary>
    /// <value>2 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Increase this weight to emphasize individual pixel classification.</para></remarks>
    internal double MaskFocalWeight { get; set; } = 2.0;

    /// <summary>The dice-loss weight of the mask objective (1).</summary>
    /// <value>1 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Increase this weight to emphasize overlap between the proposed mask and the target.</para></remarks>
    internal double MaskDiceWeight { get; set; } = 1.0;

    /// <summary>The focal loss's focusing exponent γ (0: no focusing, the cross-entropy itself).</summary>
    /// <value>0 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Larger exponents reduce the contribution of easy pixels.</para></remarks>
    internal double FocalGamma { get; set; } = 0.0;

    /// <summary>The focal loss's class balance α (0.5: both classes alike).</summary>
    /// <value>0.5 by default.</value>
    /// <remarks><para><b>For Beginners:</b> This fraction weights foreground pixels. The remaining fraction weights background pixels.</para></remarks>
    internal double FocalAlpha { get; set; } = 0.5;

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
    /// prompt), when <see cref="SegmentationModelOptions.DropRate"/> is not 0 (HQ-SAM has no dropout), when
    /// <see cref="EncoderLayerCount"/> (the ViT's block count; null takes <see cref="ModelSize"/>'s) is not positive, when
    /// <c>MaxGradNorm</c> (default 0, no clipping, as sam-hq trains) is negative, or an encoder or loss setting is out of
    /// range.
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
        if (EncoderLayerCount is <= 0)
            throw new ArgumentException("EncoderLayerCount, the ViT's block count, must be positive.", nameof(EncoderLayerCount));
        if (EncoderScale is { } scale && (scale.Width <= 0 || scale.Depth <= 0))
            throw new ArgumentException("The encoder scale divisors must be positive.", nameof(EncoderScale));
        if (!Finite(MaxGradNorm) || MaxGradNorm < 0)
            throw new ArgumentException("MaxGradNorm must be finite and non-negative (0 does not clip).", nameof(MaxGradNorm));
        if (GlobalAttentionBlocks is { Length: 0 })
            throw new ArgumentException("HQ-SAM reads the first global-attention block: GlobalAttentionBlocks needs one.", nameof(GlobalAttentionBlocks));
        if (!Finite(MaskFocalWeight) || !Finite(MaskDiceWeight) || MaskFocalWeight < 0 || MaskDiceWeight < 0 || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be finite, non-negative and not both zero.");
        if (!Finite(FocalGamma) || FocalGamma < 0) throw new ArgumentException("FocalGamma must be finite and non-negative.", nameof(FocalGamma));
        if (!Finite(FocalAlpha) || FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
    }

    private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
