using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for SlimSAM.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> SlimSAM is SAM ViT-B pruned to narrower widths. The defaults are the released SlimSAM-77 (EncoderDim 168, MlpDim 696); SlimSAM-50 is EncoderDim 384 and MlpDim 1536.</para>
/// </remarks>
public class SlimSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with the paper's defaults.</summary>
    public SlimSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SlimSAMOptions(SlimSAMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        EncoderDim = other.EncoderDim;
        MlpDim = other.MlpDim;
        EncoderDepth = other.EncoderDepth;
        EncoderHeads = other.EncoderHeads;
        WindowSize = other.WindowSize;
        GlobalAttentionBlocks = (int[])other.GlobalAttentionBlocks.Clone();
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaskFocalWeight = other.MaskFocalWeight;
        MaskDiceWeight = other.MaskDiceWeight;
        FocalGamma = other.FocalGamma;
        FocalAlpha = other.FocalAlpha;
        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
    }

    /// <summary>Gets or sets the pruned ViT's width. Default: 168 (SlimSAM-77; SlimSAM-50 is 384).</summary>
    public int EncoderDim { get; set; } = 168;

    /// <summary>Gets or sets the pruned ViT's MLP width. Default: 696 (SlimSAM-77; SlimSAM-50 is 1536).</summary>
    public int MlpDim { get; set; } = 696;

    /// <summary>Gets or sets the ViT's blocks. Default: 12 (SAM ViT-B's).</summary>
    public int EncoderDepth { get; set; } = 12;

    /// <summary>Gets or sets the attention heads (pruning narrows each head). Default: 12.</summary>
    public int EncoderHeads { get; set; } = 12;

    /// <summary>Gets or sets the attention window of the windowed blocks. Default: 14.</summary>
    public int WindowSize { get; set; } = 14;

    /// <summary>Gets or sets the blocks that attend globally. Default: 2, 5, 8, 11 (SAM ViT-B's).</summary>
    public int[] GlobalAttentionBlocks { get; set; } = { 2, 5, 8, 11 };

    /// <summary>Gets or sets the default optimizer's learning rate. Default: 1e-4.</summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the default optimizer's weight decay. Default: 0.01.</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the focal-loss weight in the mask objective. The default, 20, is SAM's focal:dice ratio of 20:1
    /// (Kirillov et al. 2023, §3), the recipe SlimSAM fine-tunes with.
    /// </summary>
    public double MaskFocalWeight { get; set; } = 20.0;

    /// <summary>Gets or sets the dice-loss weight in the mask objective. The default, 1, is SAM's focal:dice ratio.</summary>
    public double MaskDiceWeight { get; set; } = 1.0;

    /// <summary>Gets or sets the focal loss's focusing exponent γ. The default, 2, is SAM's (Lin et al.'s).</summary>
    public double FocalGamma { get; set; } = 2.0;

    /// <summary>Gets or sets the focal loss's class balance α. The default, 0.25, is SAM's (Lin et al.'s).</summary>
    public double FocalAlpha { get; set; } = 0.25;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when NumClasses is not 1 (SlimSAM predicts class-agnostic masks for a
    /// prompt), or an encoder or loss setting is out of range.</exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("SlimSAM predicts class-agnostic masks for a prompt: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        // The SAM encoders have no dropout (nor do the official ones), so a dropout rate would silently do nothing.
        if (DropRate != 0) throw new ArgumentException("SlimSAM's encoder has no dropout: DropRate must be 0.", nameof(DropRate));
        if (EncoderDim <= 0 || MlpDim <= 0 || EncoderDepth <= 0 || EncoderHeads <= 0 || WindowSize <= 0)
            throw new ArgumentException("The encoder width, MLP width, depth, heads and window must be positive.");
        if (EncoderDim % EncoderHeads != 0)
            throw new ArgumentException($"EncoderDim {EncoderDim} must divide by EncoderHeads {EncoderHeads}.", nameof(EncoderDim));
        if (GlobalAttentionBlocks is null || GlobalAttentionBlocks.Any(b => b < 0 || b >= EncoderDepth))
            throw new ArgumentException("Every global attention block must be one of the encoder's blocks.", nameof(GlobalAttentionBlocks));
        if (!Finite(LearningRate) || LearningRate <= 0 || !Finite(WeightDecay) || WeightDecay < 0)
            throw new ArgumentException("LearningRate must be finite and positive, and WeightDecay finite and non-negative.");
        if (!Finite(MaskFocalWeight) || !Finite(MaskDiceWeight) || MaskFocalWeight < 0 || MaskDiceWeight < 0
            || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be finite, non-negative and not both zero.");
        if (!Finite(FocalGamma) || FocalGamma < 0) throw new ArgumentException("FocalGamma must be finite and non-negative.", nameof(FocalGamma));
        if (!Finite(FocalAlpha) || FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
    }

    private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
