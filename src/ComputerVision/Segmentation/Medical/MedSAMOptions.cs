using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for MedSAM universal medical segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the MedSAM model. Default values follow the original paper settings.</para>
/// </remarks>
public class MedSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MedSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
        ModelSize = MedSAMModelSize.ViTBase;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MedSAMOptions(MedSAMOptions other)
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
        ModelSize = other.ModelSize;
        EncoderDim = other.EncoderDim;
        EncoderDepth = other.EncoderDepth;
        EncoderHeads = other.EncoderHeads;
        GlobalAttentionBlocks = (int[])other.GlobalAttentionBlocks.Clone();
        BoxShift = other.BoxShift;
    }

    /// <summary>Gets or sets the ViT's width. Default: 768 (SAM ViT-B, which MedSAM fine-tunes).</summary>
    public int EncoderDim { get; set; } = 768;

    /// <summary>Gets or sets the ViT's blocks. Default: 12 (ViT-B).</summary>
    public int EncoderDepth { get; set; } = 12;

    /// <summary>Gets or sets the ViT's attention heads. Default: 12 (ViT-B).</summary>
    public int EncoderHeads { get; set; } = 12;

    /// <summary>Gets or sets the blocks that attend globally; the others attend within windows. Default: 2, 5, 8, 11
    /// (ViT-B).</summary>
    public int[] GlobalAttentionBlocks { get; set; } = { 2, 5, 8, 11 };

    /// <summary>
    /// Gets or sets the largest random shift, in pixels, by which training moves each side of the ground-truth box
    /// outwards. Default: 20 (<c>bbox_shift</c> in MedSAM's <c>train_one_gpu.py</c>).
    /// </summary>
    public int BoxShift { get; set; } = 20;

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>MedSAMModelSize.ViTBase</c>.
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
    public MedSAMModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not 1 (MedSAM predicts the one mask inside its
    /// box), when <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when an encoder size
    /// or <see cref="BoxShift"/> is out of range.
    /// </exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("MedSAM predicts the one mask inside its box: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        // The SAM encoders have no dropout (nor do the official ones), so a dropout rate would silently do nothing.
        if (DropRate != 0) throw new ArgumentException("MedSAM's encoder has no dropout: DropRate must be 0.", nameof(DropRate));
        if (EncoderDim <= 0 || EncoderDepth <= 0 || EncoderHeads <= 0)
            throw new ArgumentException("The encoder width, depth and heads must be positive.");
        if (EncoderDim % EncoderHeads != 0)
            throw new ArgumentException($"EncoderDim {EncoderDim} must divide by EncoderHeads {EncoderHeads}.", nameof(EncoderDim));
        if (GlobalAttentionBlocks is null || GlobalAttentionBlocks.Any(b => b < 0 || b >= EncoderDepth))
            throw new ArgumentException("Every global attention block must be one of the encoder's blocks.", nameof(GlobalAttentionBlocks));
        if (BoxShift < 0) throw new ArgumentException("BoxShift must be non-negative.", nameof(BoxShift));
    }
}
