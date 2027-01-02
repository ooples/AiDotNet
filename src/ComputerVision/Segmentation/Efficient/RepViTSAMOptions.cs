using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for RepViT-SAM real-time mobile SAM.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the RepViTSAM model. The defaults build the official network
/// (THU-MIG/RepViT <c>build_sam_repvit</c>): the RepViT-M2.3 image encoder with SAM's prompt encoder and mask decoder.</para>
/// </remarks>
public class RepViTSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public RepViTSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public RepViTSAMOptions(RepViTSAMOptions other)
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
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        StageWidths = (int[])other.StageWidths.Clone();
        StageDepths = (int[])other.StageDepths.Clone();
        MaskFocalWeight = other.MaskFocalWeight;
        MaskDiceWeight = other.MaskDiceWeight;
        FocalGamma = other.FocalGamma;
        FocalAlpha = other.FocalAlpha;
    }

    /// <summary>The RepViT stage widths (official <c>repvit</c> table, RepViT-M2.3: 80, 160, 320, 640).</summary>
    /// <value>Channel counts, one for each of the four stages.</value>
    /// <remarks><para><b>For Beginners:</b> A wider stage can represent more features at each location.</para></remarks>
    internal int[] StageWidths { get; set; } = { 80, 160, 320, 640 };

    /// <summary>The RepViT stage depths, each stage after the first counting its downsampling block (official: 7, 8, 36, 3).</summary>
    /// <value>Block counts in order from the first stage to the last.</value>
    /// <remarks><para><b>For Beginners:</b> More blocks let each stage refine its features more times.</para></remarks>
    internal int[] StageDepths { get; set; } = { 7, 8, 36, 3 };

    /// <summary>The focal-loss weight of SAM's mask objective (20, SAM's focal:dice ratio of 20:1).</summary>
    /// <value>20 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Increase this weight to emphasize individual pixel classification.</para></remarks>
    internal double MaskFocalWeight { get; set; } = 20.0;

    /// <summary>The dice-loss weight of SAM's mask objective (1).</summary>
    /// <value>1 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Increase this weight to emphasize overlap between the proposed mask and the target.</para></remarks>
    internal double MaskDiceWeight { get; set; } = 1.0;

    /// <summary>The focal loss's focusing exponent γ (2).</summary>
    /// <value>2 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Larger exponents reduce the contribution of easy pixels.</para></remarks>
    internal double FocalGamma { get; set; } = 2.0;

    /// <summary>The focal loss's class balance α (0.25).</summary>
    /// <value>0.25 by default.</value>
    /// <remarks><para><b>For Beginners:</b> This fraction weights foreground pixels. The remaining fraction weights background pixels.</para></remarks>
    internal double FocalAlpha { get; set; } = 0.25;

    /// <summary>
    /// The AdamW learning rate used when the caller supplies no optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The RepViT reference training recipe uses AdamW with a 1e-3 learning rate. Keeping the
    /// value in the options preserves caller configurability while making the default explicit.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The learning rate controls how large each training update is. This
    /// default follows the reference recipe and can still be changed for a specific data set.
    /// </para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// The decoupled AdamW weight decay used when the caller supplies no optimizer.
    /// </summary>
    public double WeightDecay { get; set; } = 0.025;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not 1 (RepViT-SAM predicts class-agnostic masks for
    /// a prompt), <see cref="SegmentationModelOptions.DropRate"/> is not 0, or an encoder or loss setting is out of range.
    /// </exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("RepViT-SAM predicts class-agnostic masks for a prompt: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException("RepViT-SAM's encoder applies no dropout: DropRate must be 0.", nameof(DropRate));
        if (StageWidths is not { Length: 4 } widths || StageDepths is not { Length: 4 } depths)
            throw new ArgumentException("RepViT-SAM's encoder has four stages: StageWidths and StageDepths need four entries each.");
        for (int s = 0; s < 4; s++)
        {
            if (widths[s] <= 0 || widths[s] % 8 != 0)
                throw new ArgumentException("Every RepViT stage width must be a positive multiple of 8.", nameof(StageWidths));
            if (depths[s] < (s == 0 ? 1 : 2))
                throw new ArgumentException("The first RepViT stage needs a block, and every later stage its downsampling block and one more.", nameof(StageDepths));
        }
        if (!Finite(MaskFocalWeight) || !Finite(MaskDiceWeight) || MaskFocalWeight < 0 || MaskDiceWeight < 0 || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be finite, non-negative and not both zero.");
        if (!Finite(FocalGamma) || FocalGamma < 0) throw new ArgumentException("FocalGamma must be finite and non-negative.", nameof(FocalGamma));
        if (!Finite(FocalAlpha) || FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
        if (!Finite(LearningRate) || LearningRate <= 0) throw new ArgumentException("LearningRate must be finite and positive.", nameof(LearningRate));
        if (!Finite(WeightDecay) || WeightDecay < 0) throw new ArgumentException("WeightDecay must be finite and non-negative.", nameof(WeightDecay));
    }

    private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
