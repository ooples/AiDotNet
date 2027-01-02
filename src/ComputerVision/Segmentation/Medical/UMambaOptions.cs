using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for U-Mamba CNN+Mamba medical segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the UMamba model. Default values follow the original paper settings.</para>
/// </remarks>
public class UMambaOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public UMambaOptions()
    {
        NumClasses = 14;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public UMambaOptions(UMambaOptions other)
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
        Variant = other.Variant;
        SpatialDimensions = other.SpatialDimensions;
    }

    /// <summary>
    /// Gets or sets which U-Mamba network to build.
    /// Default: <c>UMambaVariant.Bot</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The paper has two networks: U-Mamba_Bot adds one Mamba layer at the bottleneck,
    /// U-Mamba_Enc adds them throughout the encoder (more global context, more compute). U-Mamba_Enc's layers are
    /// sized for the architecture's input size, so it only accepts inputs of that size.
    /// </para>
    /// </remarks>
    public UMambaVariant Variant { get; set; } = UMambaVariant.Bot;

    /// <summary>
    /// Gets or sets whether the network convolves images (2) or volumes (3).
    /// Default: <c>3</c>, the volumetric setting of the paper's CT and MR experiments.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With 2 the model segments images <c>[C, H, W]</c>; with 3 it segments volumes
    /// <c>[C, D, H, W]</c> with U-Mamba's 3D networks, planned for a patch whose depth equals its height.
    /// </para>
    /// </remarks>
    public int SpatialDimensions { get; set; } = 3;

    /// <inheritdoc/>
    /// <remarks>The default loss reads class labels, so <see cref="SegmentationModelOptions.IgnoreIndex"/> applies.</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not 0 (the U-Mamba networks have no dropout), or when
    /// <see cref="SpatialDimensions"/> is not 2 or 3.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <see cref="Variant"/> is not a defined variant.</exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException($"U-Mamba has no dropout (the official networks set no dropout_op), so DropRate must be 0 (was {DropRate}).", nameof(DropRate));
        if (!Enum.IsDefined(typeof(UMambaVariant), Variant))
            throw new ArgumentOutOfRangeException(nameof(Variant), Variant, "Unknown U-Mamba variant.");
        if (SpatialDimensions != 2 && SpatialDimensions != 3)
            throw new ArgumentException($"SpatialDimensions must be 2 or 3 (was {SpatialDimensions}).", nameof(SpatialDimensions));
    }
}
