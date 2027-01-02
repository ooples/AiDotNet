using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for EdgeSAM.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> EdgeSAM is SAM with EdgeSAM's RepViT-M1 convolutional image encoder.</para>
/// </remarks>
public class EdgeSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with the paper's defaults.</summary>
    public EdgeSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public EdgeSAMOptions(EdgeSAMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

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

    /// <summary>
    /// Gets or sets the focal-loss weight in the mask objective. The default, 20, is SAM's focal:dice ratio of 20:1
    /// (Kirillov et al. 2023, §3), the recipe EdgeSAM fine-tunes with.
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
    /// <exception cref="ArgumentException">Thrown when NumClasses is not 1 (EdgeSAM predicts class-agnostic masks for a
    /// prompt), or an encoder or loss setting is out of range.</exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("EdgeSAM predicts class-agnostic masks for a prompt: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException("EdgeSAM's encoder applies no dropout: DropRate must be 0.", nameof(DropRate));
        if (!IsFinite(MaskFocalWeight) || !IsFinite(MaskDiceWeight) || !IsFinite(FocalGamma) || !IsFinite(FocalAlpha))
            throw new ArgumentException("MaskFocalWeight, MaskDiceWeight, FocalGamma and FocalAlpha must be finite numbers.");
        if (MaskFocalWeight < 0 || MaskDiceWeight < 0 || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be non-negative and not both zero.");
        if (FocalGamma < 0) throw new ArgumentException("FocalGamma must be non-negative.", nameof(FocalGamma));
        if (FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
