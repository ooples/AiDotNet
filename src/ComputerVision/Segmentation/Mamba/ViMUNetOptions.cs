using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Mamba;

/// <summary>
/// Configuration options for ViM-UNet Vision Mamba + U-Net biomedical segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the ViMUNet model. Default values follow the original paper settings.</para>
/// </remarks>
public class ViMUNetOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public ViMUNetOptions()
    {
        NumClasses = 14;
        DropRate = 0;
        ModelSize = VisionMambaModelSize.Tiny;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public ViMUNetOptions(ViMUNetOptions other)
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
    }

    /// <summary>
    /// Gets or sets the Vision Mamba encoder: Vim-Tiny (width 192) or Vim-Small (width 384), 24 layers each.
    /// Default: <c>VisionMambaModelSize.Tiny</c>, the encoder of the paper's ViM-UNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The encoder reads the image as a sequence of 16x16 patches; a wider encoder is more
    /// accurate and slower. The reference implementation also accepts Vim-Base, which has no published checkpoint.
    /// </para>
    /// </remarks>
    public VisionMambaModelSize ModelSize { get; set; }

    /// <inheritdoc/>
    /// <remarks>The default loss reads class labels, so <see cref="SegmentationModelOptions.IgnoreIndex"/> applies.</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when <see cref="ModelSize"/> is not
    /// a defined size.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (!Enum.IsDefined(typeof(VisionMambaModelSize), ModelSize))
            throw new ArgumentException($"ModelSize {ModelSize} is not a defined Vision Mamba size.", nameof(ModelSize));
    }
}
