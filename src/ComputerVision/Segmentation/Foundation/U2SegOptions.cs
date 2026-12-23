using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the U2Seg model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> U2Seg is a unified unsupervised segmentation framework that performs
/// instance, semantic, and panoptic segmentation without requiring any human annotations.
/// The ResNet-FPN and cascade heads have no dropout. Earlier releases inherited
/// DropRate and IgnoreIndex from SegmentationModelOptions even though neither applied to U2Seg.
/// </para>
/// </remarks>
public class U2SegOptions : ModelHyperparameterOptions, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with default values.</summary>
    public U2SegOptions()
    {
        NumClasses = 28;    // u2seg_R50_800.yaml SEM_SEG_HEAD.NUM_CLASSES (27 stuff clusters + things)
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public U2SegOptions(U2SegOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        NumClasses = other.NumClasses;
        NumInstanceClasses = other.NumInstanceClasses;
        CustomLayerRole = other.CustomLayerRole;
        ArchitectureOverride = other.ArchitectureOverride;
    }

    /// <summary>Number of semantic classes predicted at each pixel.</summary>
    /// <value>28 by default, comprising 27 stuff clusters and one foreground class.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets the number of labels the semantic head can assign to a pixel.
    /// Use <see cref="NumInstanceClasses"/> to configure the separate cascade mask head.</para>
    /// </remarks>
    public int NumClasses { get; set; }

    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => AiDotNet.Models.NonPublicConfigurationCopy.Copy(source, this);
    /// <summary>Number of instance clusters in the cascade mask head. Defaults to 800.</summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The semantic head labels pixels. The instance branch separates individual
    /// objects. Set this to 0 to build only the semantic head and omit the instance parameters.</para>
    /// </remarks>
    public int NumInstanceClasses { get; set; } = 800;


    /// <summary>
    /// Gets or sets what the layers supplied through the architecture stand for: the whole network (default), or the
    /// model's backbone. Not read when the architecture supplies no layers.
    /// </summary>
    /// <value>The default is <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose Backbone to reuse a feature extractor and let U2Seg predict masks.
    /// Choose WholeNetwork when your layers already produce the final class scores.</para>
    /// <para>
    /// <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>: the layers run as a plain chain whose output is the
    /// per-pixel class scores. <see cref="AiDotNet.Enums.CustomLayerRole.Backbone"/>: U2Seg builds its
    /// feature pyramid, semantic head and cascade mask head
    /// on the layers' feature maps <c>[B, C, H, W]</c>, of any width; missing strides are resized from the maps there are.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Read only when the architecture supplies its own layers; the generated fixtures build the paper's network.")]
    public AiDotNet.Enums.CustomLayerRole CustomLayerRole { get; set; } = AiDotNet.Enums.CustomLayerRole.WholeNetwork;

    /// <summary>A network configuration that replaces the paper's (reduced widths for tests).</summary>
    internal U2SegConfiguration? ArchitectureOverride { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="NumClasses"/> is not positive or <see cref="NumInstanceClasses"/> is negative.
    /// </exception>
    public void Validate()
    {
        Require(NumClasses, nameof(NumClasses));
        if (NumInstanceClasses < 0)
            throw new ArgumentOutOfRangeException(nameof(NumInstanceClasses), "Instance class count cannot be negative.");
    }
}
