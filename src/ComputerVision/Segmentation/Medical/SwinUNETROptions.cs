using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for Swin UNETR.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SwinUNETR model. The defaults are the papers' setting:
/// volumes, the feature size 48 model (<see cref="SwinUNETRModelSize.Base"/>), no dropout, and the 14 classes of the
/// BTCV multi-organ benchmark.</para>
/// </remarks>
public class SwinUNETROptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SwinUNETROptions()
    {
        NumClasses = 14;
        DropRate = 0.0;
        ModelSize = SwinUNETRModelSize.Base;
        SpatialDimensions = 3;
        // The official fine-tuning scripts never clip the gradient.
        MaxGradNorm = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public SwinUNETROptions(SwinUNETROptions other)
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
        SpatialDimensions = other.SpatialDimensions;
    }

    /// <summary>
    /// The embedding width (MONAI's <c>feature_size</c>): Tiny 12, Small 24, Base 48 (the papers' model, about 62M
    /// parameters in 3D).
    /// </summary>
    public SwinUNETRModelSize ModelSize { get; set; }

    /// <summary>
    /// 3 (the default, the papers' setting) segments volumes <c>[C, D, H, W]</c>; 2 segments images <c>[C, H, W]</c>.
    /// </summary>
    /// <remarks>Every spatial side is zero-padded at its end to a multiple of 32 and the logits are cropped back.</remarks>
    public int SpatialDimensions { get; set; }

    /// <inheritdoc/>
    /// <remarks>The default loss reads class labels, so <see cref="SegmentationModelOptions.IgnoreIndex"/> applies.</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>Validates the options.</summary>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (!Enum.IsDefined(typeof(SwinUNETRModelSize), ModelSize))
            throw new ArgumentOutOfRangeException(nameof(ModelSize), ModelSize, "Unknown Swin UNETR model size.");
        if (SpatialDimensions != 2 && SpatialDimensions != 3)
            throw new ArgumentOutOfRangeException(nameof(SpatialDimensions), SpatialDimensions, "Swin UNETR runs in 2D or 3D.");
    }
}
