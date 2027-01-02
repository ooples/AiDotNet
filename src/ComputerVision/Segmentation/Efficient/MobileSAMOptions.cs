using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for MobileSAM.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> MobileSAM is SAM with a small TinyViT image encoder. The defaults are the released TinyViT-5M.</para>
/// </remarks>
public class MobileSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with the paper's defaults.</summary>
    public MobileSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MobileSAMOptions(MobileSAMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        EmbedDims = (int[])other.EmbedDims.Clone();
        Depths = (int[])other.Depths.Clone();
        NumHeads = (int[])other.NumHeads.Clone();
        WindowSizes = (int[])other.WindowSizes.Clone();
        MlpRatio = other.MlpRatio;
        MbConvExpandRatio = other.MbConvExpandRatio;
        LocalConvSize = other.LocalConvSize;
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

    /// <summary>Gets or sets TinyViT's stage widths. Default: 64, 128, 160, 320 (TinyViT-5M, MobileSAM's encoder).</summary>
    public int[] EmbedDims { get; set; } = { 64, 128, 160, 320 };

    /// <summary>Gets or sets TinyViT's blocks per stage (MBConv blocks in the first). Default: 2, 2, 6, 2.</summary>
    public int[] Depths { get; set; } = { 2, 2, 6, 2 };

    /// <summary>Gets or sets the attention heads per stage (the first stage is convolutional). Default: 2, 4, 5, 10.</summary>
    public int[] NumHeads { get; set; } = { 2, 4, 5, 10 };

    /// <summary>Gets or sets the attention window per stage. Default: 7, 7, 14, 7.</summary>
    public int[] WindowSizes { get; set; } = { 7, 7, 14, 7 };

    /// <summary>Gets or sets the MLP width as a multiple of a stage's width. Default: 4.</summary>
    public double MlpRatio { get; set; } = 4.0;

    /// <summary>Gets or sets the MBConv blocks' expansion. Default: 4.</summary>
    public double MbConvExpandRatio { get; set; } = 4.0;

    /// <summary>Gets or sets the depthwise convolution's kernel between attention and MLP. Default: 3.</summary>
    public int LocalConvSize { get; set; } = 3;

    /// <summary>
    /// Gets or sets the focal-loss weight in the mask objective. The default, 20, is SAM's focal:dice ratio of 20:1
    /// (Kirillov et al. 2023, §3), the recipe MobileSAM fine-tunes with.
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
    /// <exception cref="ArgumentException">Thrown when NumClasses is not 1 (MobileSAM predicts class-agnostic masks for a
    /// prompt), or an encoder or loss setting is out of range.</exception>
    public void Validate()
    {
        if (NumClasses != 1)
            throw new ArgumentException("MobileSAM predicts class-agnostic masks for a prompt: NumClasses must be 1.", nameof(NumClasses));
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException("MobileSAM's encoder applies no dropout: DropRate must be 0.", nameof(DropRate));
        if (!IsFinite(MaskFocalWeight) || !IsFinite(MaskDiceWeight) || !IsFinite(FocalGamma) || !IsFinite(FocalAlpha) || !IsFinite(MlpRatio) || !IsFinite(MbConvExpandRatio))
            throw new ArgumentException("MaskFocalWeight, MaskDiceWeight, FocalGamma, FocalAlpha, MlpRatio and MbConvExpandRatio must be finite numbers.");
        if (EmbedDims is not { } embedDims || Depths is not { } depths || NumHeads is not { } numHeads || WindowSizes is not { } windowSizes)
            throw new ArgumentException("EmbedDims, Depths, NumHeads and WindowSizes must be set.");
        int stages = embedDims.Length;
        // TinyViT's stem is stride 4 and every patch merge but the last (stride 1) halves the grid, so only four
        // stages reach the stride-16 embedding grid SAM's prompt encoder and mask decoder are built for.
        if (stages != 4 || depths.Length != stages || numHeads.Length != stages || windowSizes.Length != stages)
            throw new ArgumentException("EmbedDims, Depths, NumHeads and WindowSizes need one entry per stage, and exactly four stages (SAM's decoder expects the stride-16 grid four TinyViT stages produce).");
        for (int s = 0; s < stages; s++)
        {
            if (embedDims[s] <= 0 || depths[s] <= 0 || windowSizes[s] <= 0 || numHeads[s] <= 0)
                throw new ArgumentException("Every stage width, depth, head count and window must be positive.");
            if (s > 0 && embedDims[s] % numHeads[s] != 0)
                throw new ArgumentException($"Stage {s}'s width {embedDims[s]} must divide by its {numHeads[s]} heads.");
        }
        if (embedDims[0] % 2 != 0) throw new ArgumentException("The first stage width must be even (the stem halves it).", nameof(EmbedDims));
        if (!IsFinite(MlpRatio) || MlpRatio <= 0 || !IsFinite(MbConvExpandRatio) || MbConvExpandRatio <= 0)
            throw new ArgumentException("MlpRatio and MbConvExpandRatio must be finite and positive.");
        if (LocalConvSize <= 0 || LocalConvSize % 2 == 0) throw new ArgumentException("LocalConvSize must be a positive odd kernel.", nameof(LocalConvSize));
        if (!IsFinite(MaskFocalWeight) || !IsFinite(MaskDiceWeight) || MaskFocalWeight < 0 || MaskDiceWeight < 0
            || MaskFocalWeight + MaskDiceWeight <= 0)
            throw new ArgumentException("The mask loss weights must be finite, non-negative and not both zero.");
        if (!IsFinite(FocalGamma) || FocalGamma < 0) throw new ArgumentException("FocalGamma must be finite and non-negative.", nameof(FocalGamma));
        if (!IsFinite(FocalAlpha) || FocalAlpha < 0 || FocalAlpha > 1) throw new ArgumentException("FocalAlpha must be in [0, 1].", nameof(FocalAlpha));
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
