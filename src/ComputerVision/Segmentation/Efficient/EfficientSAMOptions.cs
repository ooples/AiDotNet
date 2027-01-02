using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for EfficientSAM.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> EfficientSAM is a SAM-style model with a small plain ViT encoder pretrained to reproduce SAM's features. The defaults are EfficientSAM-Ti (EncoderDim 192, 3 heads); EfficientSAM-S is 384 and 6.</para>
/// </remarks>
public class EfficientSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with the paper's defaults.</summary>
    public EfficientSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public EfficientSAMOptions(EfficientSAMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        EncoderDim = other.EncoderDim;
        EncoderDepth = other.EncoderDepth;
        EncoderHeads = other.EncoderHeads;
        MlpRatio = other.MlpRatio;
        MaxPromptPoints = other.MaxPromptPoints;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaskFocalWeight = other.MaskFocalWeight;
        MaskDiceWeight = other.MaskDiceWeight;
        FocalGamma = other.FocalGamma;
        FocalAlpha = other.FocalAlpha;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
    }

    /// <summary>Gets or sets the ViT's width. Default: 192 (EfficientSAM-Ti; EfficientSAM-S is 384).</summary>
    public int EncoderDim { get; set; } = 192;

    /// <summary>Gets or sets the ViT's blocks. Default: 12.</summary>
    public int EncoderDepth { get; set; } = 12;

    /// <summary>Gets or sets the ViT's attention heads. Default: 3 (EfficientSAM-Ti; EfficientSAM-S has 6).</summary>
    public int EncoderHeads { get; set; } = 3;

    /// <summary>Gets or sets the ViT's MLP width as a multiple of its width. Default: 4.</summary>
    public double MlpRatio { get; set; } = 4.0;

    /// <summary>Gets or sets how many prompt points (a box is two) the decoder takes, padding or cutting to it.
    /// Default: 6 (<c>decoder_max_num_input_points</c>).</summary>
    public int MaxPromptPoints { get; set; } = 6;

    /// <summary>Gets or sets the default optimizer's learning rate. Default: 2e-4.</summary>
    public double LearningRate { get; set; } = 2e-4;

    /// <summary>Gets or sets the default optimizer's weight decay. Default: 0.05.</summary>
    public double WeightDecay { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the focal-loss weight in the mask objective. The default, 20, is SAM's focal:dice ratio of 20:1
    /// (Kirillov et al. 2023, §3), the recipe EfficientSAM fine-tunes with.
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
    /// <exception cref="ArgumentException">Thrown when NumClasses is not 1 (EfficientSAM predicts class-agnostic masks for a
    /// prompt), or an encoder or loss setting is out of range.</exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("EfficientSAM predicts class-agnostic masks for a prompt: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException("EfficientSAM's encoder applies no dropout: DropRate must be 0.", nameof(DropRate));
        if (!IsFinite(MaskFocalWeight) || !IsFinite(MaskDiceWeight) || !IsFinite(FocalGamma) || !IsFinite(FocalAlpha) || !IsFinite(MlpRatio) || !IsFinite(LearningRate) || !IsFinite(WeightDecay))
            throw new ArgumentException("MaskFocalWeight, MaskDiceWeight, FocalGamma, FocalAlpha, MlpRatio, LearningRate and WeightDecay must be finite numbers.");
        if (EncoderDim <= 0 || EncoderDepth <= 0 || EncoderHeads <= 0 || MlpRatio <= 0)
            throw new ArgumentException("The encoder width, depth, heads and MLP ratio must be positive.");
        if (EncoderDim % EncoderHeads != 0)
            throw new ArgumentException($"EncoderDim {EncoderDim} must divide by EncoderHeads {EncoderHeads}.", nameof(EncoderDim));
        if (MaxPromptPoints < 2) throw new ArgumentException("MaxPromptPoints must be at least 2 (a box is two points).", nameof(MaxPromptPoints));
        if (!IsFinite(LearningRate) || LearningRate <= 0 || !IsFinite(WeightDecay) || WeightDecay < 0)
            throw new ArgumentException("LearningRate must be finite and positive, and WeightDecay finite and non-negative.");
        if (!IsFinite(MaskFocalWeight) || !IsFinite(MaskDiceWeight) || MaskFocalWeight < 0 || MaskDiceWeight < 0
            || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be finite, non-negative and not both zero.");
        if (!IsFinite(FocalGamma) || FocalGamma < 0) throw new ArgumentException("FocalGamma must be finite and non-negative.", nameof(FocalGamma));
        if (!IsFinite(FocalAlpha) || FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
